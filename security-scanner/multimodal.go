package main

import (
	"archive/zip"
	"bytes"
	"encoding/base64"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"strings"
)

type ExtractedText struct {
	Text      string `json:"text"`
	Format    string `json:"format"`
	Warnings  []string `json:"warnings,omitempty"`
}

func extractText(content []byte, contentType string) (*ExtractedText, error) {
	ct := strings.ToLower(contentType)

	switch {
	case strings.HasPrefix(ct, "text/"):
		return extractTextContent(content), nil

	case strings.HasPrefix(ct, "image/"):
		return extractImageText(content)

	case ct == "application/pdf":
		return extractPDFText(content)

	case ct == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
		return extractDOCXText(content)

	case strings.Contains(ct, "html") || strings.Contains(ct, "xhtml"):
		return extractHTMLText(content)

	default:
		if looksLikeBase64(content) {
			decoded, err := base64.StdEncoding.DecodeString(string(bytes.TrimSpace(content)))
			if err == nil && len(decoded) > 0 {
				contentType = detectContentType(decoded)
				if contentType != ct {
					return extractText(decoded, contentType)
				}
			}
		}
		return nil, fmt.Errorf("unsupported content type: %s", ct)
	}
}

func extractTextContent(content []byte) *ExtractedText {
	return &ExtractedText{
		Text:   string(content),
		Format: "text",
	}
}

func extractImageText(content []byte) (*ExtractedText, error) {
	tmpFile, err := os.CreateTemp("", "scan-img-*")
	if err != nil {
		return nil, fmt.Errorf("create temp file: %w", err)
	}
	tmpPath := tmpFile.Name()
	defer os.Remove(tmpPath)

	if _, err := tmpFile.Write(content); err != nil {
		tmpFile.Close()
		return nil, fmt.Errorf("write temp file: %w", err)
	}
	tmpFile.Close()

	tesseractPath, err := exec.LookPath("tesseract")
	if err != nil {
		return nil, fmt.Errorf("tesseract not installed: %w", err)
	}

	outPath := tmpPath + "-out"
	cmd := exec.Command(tesseractPath, tmpPath, outPath, "--psm", "6")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("tesseract failed: %w (stderr: %s)", err, stderr.String())
	}

	outFile := outPath + ".txt"
	defer os.Remove(outFile)

	data, err := os.ReadFile(outFile)
	if err != nil {
		return nil, fmt.Errorf("read tesseract output: %w", err)
	}

	text := strings.TrimSpace(string(data))
	if text == "" {
		return &ExtractedText{
			Text:     "",
			Format:   "image",
			Warnings: []string{"no text detected in image"},
		}, nil
	}

	return &ExtractedText{
		Text:   text,
		Format: "image",
	}, nil
}

func extractPDFText(content []byte) (*ExtractedText, error) {
	tmpFile, err := os.CreateTemp("", "scan-pdf-*")
	if err != nil {
		return nil, fmt.Errorf("create temp file: %w", err)
	}
	tmpPath := tmpFile.Name()
	defer os.Remove(tmpPath)

	if _, err := tmpFile.Write(content); err != nil {
		tmpFile.Close()
		return nil, fmt.Errorf("write temp file: %w", err)
	}
	tmpFile.Close()

	pdftotextPath, err := exec.LookPath("pdftotext")
	if err != nil {
		return extractPDFTextGo(content)
	}

	outPath := tmpPath + ".txt"
	defer os.Remove(outPath)

	cmd := exec.Command(pdftotextPath, tmpPath, outPath)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("pdftotext failed: %w (stderr: %s)", err, stderr.String())
	}

	data, err := os.ReadFile(outPath)
	if err != nil {
		return nil, fmt.Errorf("read pdftotext output: %w", err)
	}

	return &ExtractedText{
		Text:   string(data),
		Format: "pdf",
	}, nil
}

func extractPDFTextGo(content []byte) (*ExtractedText, error) {
	rd := bytes.NewReader(content)
	r, err := zip.NewReader(rd, int64(len(content)))
	if err != nil {
		return nil, fmt.Errorf("not a valid PDF/zip: %w", err)
	}

	var textParts []string
	for _, f := range r.File {
		if strings.HasSuffix(f.Name, ".xml") {
			rc, err := f.Open()
			if err != nil {
				continue
			}
			data, _ := io.ReadAll(rc)
			rc.Close()
			textParts = append(textParts, extractTextFromXML(string(data)))
		}
	}

	if len(textParts) == 0 {
		return nil, fmt.Errorf("pdftotext not available and Go fallback failed")
	}

	return &ExtractedText{
		Text:   strings.Join(textParts, "\n"),
		Format: "pdf",
	}, nil
}

func extractDOCXText(content []byte) (*ExtractedText, error) {
	rd := bytes.NewReader(content)
	r, err := zip.NewReader(rd, int64(len(content)))
	if err != nil {
		return nil, fmt.Errorf("invalid DOCX (not a zip): %w", err)
	}

	var textParts []string
	for _, f := range r.File {
		if f.Name == "word/document.xml" {
			rc, err := f.Open()
			if err != nil {
				return nil, fmt.Errorf("open document.xml: %w", err)
			}
			data, _ := io.ReadAll(rc)
			rc.Close()
			textParts = append(textParts, extractTextFromXML(string(data)))
			break
		}
	}

	if len(textParts) == 0 {
		return nil, fmt.Errorf("word/document.xml not found in DOCX")
	}

	return &ExtractedText{
		Text:   strings.Join(textParts, "\n"),
		Format: "docx",
	}, nil
}

func extractHTMLText(content []byte) (*ExtractedText, error) {
	text := stripHTMLTags(string(content))
	return &ExtractedText{
		Text:   text,
		Format: "html",
	}, nil
}

func stripHTMLTags(s string) string {
	var buf bytes.Buffer
	inTag := false
	for _, r := range s {
		switch {
		case r == '<':
			inTag = true
		case r == '>':
			inTag = false
		case !inTag:
			buf.WriteRune(r)
		}
	}
	result := buf.String()
	result = strings.ReplaceAll(result, "&amp;", "&")
	result = strings.ReplaceAll(result, "&lt;", "<")
	result = strings.ReplaceAll(result, "&gt;", ">")
	result = strings.ReplaceAll(result, "&quot;", "\"")
	result = strings.ReplaceAll(result, "&#39;", "'")
	result = strings.ReplaceAll(result, "&nbsp;", " ")
	return strings.TrimSpace(result)
}

func extractTextFromXML(xml string) string {
	var buf bytes.Buffer
	inTag := false
	for _, r := range xml {
		switch {
		case r == '<':
			inTag = true
		case r == '>':
			inTag = false
			buf.WriteRune(' ')
		case !inTag:
			buf.WriteRune(r)
		}
	}
	return strings.TrimSpace(buf.String())
}

var base64Prefixes = []string{
	"/9j/", "iVBOR", "Qk0", "R0lGOD", "AAAB", "AAAA",
}

func looksLikeBase64(data []byte) bool {
	s := strings.TrimSpace(string(data))
	if len(s) < 100 {
		return false
	}
	for _, p := range base64Prefixes {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	nonBase64 := 0
	for _, b := range []byte(s) {
		if !((b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') || b == '+' || b == '/' || b == '=' || b == '\n' || b == '\r') {
			nonBase64++
		}
	}
	return float64(nonBase64)/float64(len(s)) < 0.01 && len(s) >= 100
}

func detectContentType(data []byte) string {
	if len(data) < 12 {
		return "application/octet-stream"
	}
	switch {
	case data[0] == 0xFF && data[1] == 0xD8:
		return "image/jpeg"
	case data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47:
		return "image/png"
	case data[0] == 0x47 && data[1] == 0x49 && data[2] == 0x46:
		return "image/gif"
	case data[0] == 0x42 && data[1] == 0x4D:
		return "image/bmp"
	case data[0] == 0x25 && data[1] == 0x50 && data[2] == 0x44 && data[3] == 0x46:
		return "application/pdf"
	case data[0] == 0x50 && data[1] == 0x4B && data[2] == 0x03 && data[3] == 0x04:
		return "application/zip"
	default:
		if looksLikeText(string(data)) {
			return "text/plain"
		}
		return "application/octet-stream"
	}
}

func looksLikeText(s string) bool {
	if len(s) == 0 {
		return false
	}
	control := 0
	for _, b := range []byte(s) {
		if b == 0 || b == 0xFF {
			return false
		}
		if b < 32 && b != '\n' && b != '\r' && b != '\t' {
			control++
		}
	}
	return float64(control)/float64(len(s)) < 0.1
}

func init() {
	if _, err := exec.LookPath("pdftotext"); err == nil {
		log.Println("[multimodal] pdftotext available for PDF extraction")
	}
	if _, err := exec.LookPath("tesseract"); err == nil {
		log.Println("[multimodal] tesseract available for image OCR")
	}
}
