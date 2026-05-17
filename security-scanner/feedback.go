package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const maxFeedbackFileSize = 100 * 1024 * 1024 // 100 MB before rotation

type FeedbackEntry struct {
	Timestamp    string     `json:"timestamp"`
	ContentHash  string     `json:"contentHash"`
	ContentLen   int        `json:"contentLen"`
	Findings     []Finding  `json:"findings"`
	ScanAction   string     `json:"scanAction"`
	ScanScore    float64    `json:"scanScore"`
	CorrectLabel string     `json:"correctLabel"`
	Reason       string     `json:"reason,omitempty"`
	MLScore      float64    `json:"mlScore,omitempty"`
	MLThreat     bool       `json:"mlThreat,omitempty"`
}

type FeedbackStore struct {
	mu       sync.RWMutex
	entries  []FeedbackEntry
	filePath string
	maxEntries int
	file     *os.File
	buf      *bufio.Writer

	fpCount   atomic.Int64
	fnCount   atomic.Int64
	totalFb   atomic.Int64
}

var feedbackStore = &FeedbackStore{
	maxEntries: 100000,
}

type patternStat struct {
	ID       string `json:"id"`
	FPCount  int64  `json:"fpCount"`
	FNCount  int64  `json:"fnCount"`
	HitCount int64  `json:"hitCount"`
}

var patternStats = struct {
	sync.RWMutex
	stats map[string]*patternStat
}{stats: map[string]*patternStat{}}

func openFeedbackFile(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0600)
	if err != nil {
		return nil, err
	}
	return f, nil
}

func rotateFeedbackFile(path string) error {
	info, err := os.Stat(path)
	if err != nil {
		return nil // file doesn't exist yet, no rotation needed
	}
	if info.Size() < maxFeedbackFileSize {
		return nil
	}
	rotated := path + "." + time.Now().UTC().Format("20060102-150405")
	if err := os.Rename(path, rotated); err != nil {
		return fmt.Errorf("rotate feedback: %w", err)
	}
	log.Printf("[feedback] rotated to %s (%d bytes)", rotated, info.Size())
	return nil
}

func initFeedbackStore() {
	dir := os.Getenv("SCANNER_FEEDBACK_DIR")
	if dir == "" {
		dir = "/app"
	}
	os.MkdirAll(dir, 0700)
	feedbackStore.filePath = filepath.Join(dir, "feedback.jsonl")

	// Rotate if oversized
	_ = rotateFeedbackFile(feedbackStore.filePath)

	// Open file handle for appending
	f, err := openFeedbackFile(feedbackStore.filePath)
	if err != nil {
		log.Printf("[feedback] cannot open feedback file: %v", err)
	} else {
		feedbackStore.file = f
		feedbackStore.buf = bufio.NewWriterSize(f, 64*1024) // 64KB buffer
		// Flush periodically
		go func() {
			ticker := time.NewTicker(30 * time.Second)
			defer ticker.Stop()
			for range ticker.C {
				feedbackStore.mu.Lock()
				if feedbackStore.buf != nil {
					_ = feedbackStore.buf.Flush()
				}
				feedbackStore.mu.Unlock()
			}
		}()
	}

	// Load past entries into memory (up to maxEntries)
	if data, err := os.ReadFile(feedbackStore.filePath); err == nil {
		lines := strings.Split(strings.TrimSpace(string(data)), "\n")
		start := 0
		if len(lines) > feedbackStore.maxEntries {
			start = len(lines) - feedbackStore.maxEntries
		}
		for i, line := range lines {
			if i < start || line == "" {
				continue
			}
			var entry FeedbackEntry
			if err := json.Unmarshal([]byte(line), &entry); err == nil {
				feedbackStore.mu.Lock()
				feedbackStore.entries = append(feedbackStore.entries, entry)
				feedbackStore.mu.Unlock()
				feedbackStore.totalFb.Add(1)
				updatePatternStats(entry)
			}
		}
		log.Printf("[feedback] loaded %d past entries from %s", feedbackStore.totalFb.Load(), feedbackStore.filePath)
	} else {
		log.Printf("[feedback] no existing feedback file at %s", feedbackStore.filePath)
	}

	log.Printf("[feedback] store initialized at %s", feedbackStore.filePath)
}

func recordFeedback(entry FeedbackEntry) error {
	feedbackStore.totalFb.Add(1)

	if entry.CorrectLabel == "allow" && entry.ScanAction != "allow" {
		feedbackStore.fpCount.Add(1)
	}
	if entry.CorrectLabel != "allow" && entry.ScanAction == "allow" {
		feedbackStore.fnCount.Add(1)
	}

	entry.Timestamp = time.Now().UTC().Format(time.RFC3339)
	updatePatternStats(entry)

	feedbackStore.mu.Lock()
	feedbackStore.entries = append(feedbackStore.entries, entry)
	if len(feedbackStore.entries) > feedbackStore.maxEntries {
		feedbackStore.entries = feedbackStore.entries[len(feedbackStore.entries)-feedbackStore.maxEntries:]
	}
	feedbackStore.mu.Unlock()

	data, err := json.Marshal(entry)
	if err != nil {
		return fmt.Errorf("marshal feedback: %w", err)
	}

	feedbackStore.mu.Lock()
	// Rotate if file has grown too large
	if feedbackStore.file != nil {
		_ = rotateFeedbackFile(feedbackStore.filePath)
		// Reopen after potential rotation
		f, err := openFeedbackFile(feedbackStore.filePath)
		if err == nil {
			feedbackStore.file.Close()
			feedbackStore.file = f
			feedbackStore.buf = bufio.NewWriterSize(f, 64*1024)
		}
		if _, err := feedbackStore.buf.Write(append(data, '\n')); err != nil {
			log.Printf("[feedback] write error: %v", err)
		}
	}
	feedbackStore.mu.Unlock()

	log.Printf("[feedback] recorded: action=%s correct=%s reason=%s",
		entry.ScanAction, entry.CorrectLabel, entry.Reason)
	return nil
}

func updatePatternStats(entry FeedbackEntry) {
	patternStats.Lock()
	defer patternStats.Unlock()

	for _, f := range entry.Findings {
		ps, ok := patternStats.stats[f.PatternID]
		if !ok {
			ps = &patternStat{ID: f.PatternID}
			patternStats.stats[f.PatternID] = ps
		}
		ps.HitCount++

		if entry.CorrectLabel == "allow" && entry.ScanAction != "allow" {
			ps.FPCount++
		}
		if entry.CorrectLabel != "allow" && entry.ScanAction == "allow" {
			ps.FNCount++
		}
	}

	if entry.CorrectLabel != "allow" && entry.ScanAction == "allow" {
		ps, ok := patternStats.stats["__overall__"]
		if !ok {
			ps = &patternStat{ID: "__overall__"}
			patternStats.stats["__overall__"] = ps
		}
		ps.FNCount++
	}
}

func feedbackStatsJSON() map[string]any {
	patternStats.RLock()
	topFP := make([]patternStat, 0)
	topFN := make([]patternStat, 0)
	for _, ps := range patternStats.stats {
		if ps.ID == "__overall__" {
			continue
		}
		if ps.FPCount > 0 {
			topFP = append(topFP, *ps)
		}
		if ps.FNCount > 0 {
			topFN = append(topFN, *ps)
		}
	}
	patternStats.RUnlock()

	return map[string]any{
		"totalFeedback": feedbackStore.totalFb.Load(),
		"totalFP":       feedbackStore.fpCount.Load(),
		"totalFN":       feedbackStore.fnCount.Load(),
		"fpRate":        safeDiv(feedbackStore.fpCount.Load(), feedbackStore.totalFb.Load()),
		"fnRate":        safeDiv(feedbackStore.fnCount.Load(), feedbackStore.totalFb.Load()),
		"topFP":         topFP,
		"topFN":         topFN,
	}
}

func safeDiv(a, b int64) float64 {
	if b == 0 {
		return 0
	}
	return float64(a) / float64(b)
}
