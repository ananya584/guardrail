package main

import (
	"crypto/sha256"
	"fmt"
	"log"
	"sync"
	"sync/atomic"
	"time"
)

type cachedScan struct {
	result    ScanResult
	expiresAt time.Time
}

type ScanCache struct {
	mu       sync.RWMutex
	entries  map[string]*cachedScan
	maxSize  int
	ttl      time.Duration
	hitCount atomic.Int64
	missCount atomic.Int64
}

var scanCache = &ScanCache{
	entries: make(map[string]*cachedScan),
	maxSize: 10000,
	ttl:     5 * time.Minute,
}

func cacheKey(content string) string {
	h := sha256.Sum256([]byte(content))
	return fmt.Sprintf("%x", h[:16])
}

func (c *ScanCache) get(key string) (*ScanResult, bool) {
	c.mu.RLock()
	entry, ok := c.entries[key]
	c.mu.RUnlock()

	if !ok {
		c.missCount.Add(1)
		return nil, false
	}

	if time.Now().After(entry.expiresAt) {
		// Lazy delete — avoid holding write lock for hot reads
		c.mu.Lock()
		// Double-check after acquiring write lock
		if e, stillExists := c.entries[key]; stillExists && time.Now().After(e.expiresAt) {
			delete(c.entries, key)
		}
		c.mu.Unlock()
		c.missCount.Add(1)
		return nil, false
	}

	c.hitCount.Add(1)
	return &entry.result, true
}

func (c *ScanCache) set(key string, result *ScanResult) {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Lazy eviction: purge expired entries only when near capacity
	if len(c.entries) >= c.maxSize {
		now := time.Now()
		for k, v := range c.entries {
			if now.After(v.expiresAt) {
				delete(c.entries, k)
			}
		}
	}

	// If still full, delete the oldest entry
	if len(c.entries) >= c.maxSize {
		var oldestKey string
		var oldestTime time.Time
		first := true
		for k, v := range c.entries {
			if first || v.expiresAt.Before(oldestTime) {
				oldestKey = k
				oldestTime = v.expiresAt
				first = false
			}
		}
		if oldestKey != "" {
			delete(c.entries, oldestKey)
		}
	}

	c.entries[key] = &cachedScan{
		result:    *result,
		expiresAt: time.Now().Add(c.ttl),
	}
}

func (c *ScanCache) clear() {
	c.mu.Lock()
	c.entries = make(map[string]*cachedScan)
	c.mu.Unlock()
	log.Println("[cache] scan cache cleared")
}

func (c *ScanCache) stats() map[string]any {
	c.mu.RLock()
	size := len(c.entries)
	c.mu.RUnlock()
	return map[string]any{
		"size":       size,
		"maxSize":    c.maxSize,
		"ttlSeconds": int(c.ttl.Seconds()),
		"hits":       c.hitCount.Load(),
		"misses":     c.missCount.Load(),
	}
}

func initCacheJanitor() {
	go func() {
		ticker := time.NewTicker(5 * time.Minute)
		defer ticker.Stop()
		for range ticker.C {
			c := scanCache
			// Only acquire write lock if we have entries to purge
			c.mu.RLock()
			size := len(c.entries)
			c.mu.RUnlock()
			if size == 0 {
				continue
			}

			now := time.Now()
			var stale int
			c.mu.Lock()
			for k, v := range c.entries {
				if now.After(v.expiresAt) {
					delete(c.entries, k)
					stale++
				}
			}
			if len(c.entries) == 0 {
				c.entries = make(map[string]*cachedScan)
			}
			c.mu.Unlock()
			if stale > 0 {
				log.Printf("[cache] janitor purged %d stale entries (remaining: %d)", stale, len(c.entries))
			}
		}
	}()
	log.Println("[cache] janitor started (5min interval)")
}
