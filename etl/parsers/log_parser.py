"""
Log File Parser

Extracts and structures content from log files.

Features:
- Common log format detection (Apache, Nginx, syslog, JSON)
- Timestamp extraction
- Log level detection
- Structured parsing for analysis
"""

import time
import re
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass

from etl.parsers.base import BaseParser, ParsedDocument, PageContent


@dataclass
class LogEntry:
    """Structured log entry."""
    timestamp: Optional[datetime]
    level: Optional[str]
    message: str
    raw: str
    metadata: Dict[str, Any]
    line_number: int


class LogParser(BaseParser):
    """
    Parser for log files.
    
    Supports common log formats:
    - Apache/Nginx access logs
    - Syslog format
    - JSON logs
    - Generic timestamped logs
    """
    
    supported_extensions = [".log", ".logs"]
    
    # Common log patterns
    PATTERNS = {
        "apache": re.compile(
            r'^(?P<ip>\S+) \S+ \S+ \[(?P<timestamp>[^\]]+)\] '
            r'"(?P<method>\S+) (?P<url>\S+) \S+" (?P<status>\d+) (?P<size>\S+)'
        ),
        "nginx": re.compile(
            r'^(?P<ip>\S+) - \S+ \[(?P<timestamp>[^\]]+)\] '
            r'"(?P<method>\S+) (?P<url>\S+) \S+" (?P<status>\d+) (?P<size>\d+)'
        ),
        "syslog": re.compile(
            r'^(?P<timestamp>\w{3}\s+\d+\s+\d+:\d+:\d+) '
            r'(?P<host>\S+) (?P<process>\S+): (?P<message>.+)$'
        ),
        "generic": re.compile(
            r'^(?P<timestamp>\d{4}[-/]\d{2}[-/]\d{2}[T\s]\d{2}:\d{2}:\d{2}[.,]?\d*)\s*'
            r'(?P<level>DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL)?\s*'
            r'(?P<message>.+)$',
            re.IGNORECASE
        ),
        "level_only": re.compile(
            r'^\[?(?P<level>DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL)\]?\s+'
            r'(?P<message>.+)$',
            re.IGNORECASE
        )
    }
    
    async def parse(self, content: bytes, filename: str) -> ParsedDocument:
        """
        Parse log file and extract structured content.
        
        Args:
            content: Log file bytes
            filename: Original filename
            
        Returns:
            ParsedDocument with parsed log entries and analysis
        """
        start_time = time.time()
        
        # Decode content
        try:
            text = content.decode('utf-8')
        except UnicodeDecodeError:
            text = content.decode('latin-1')
        
        lines = text.split('\n')
        entries = []
        
        # Detect log format
        log_format = self._detect_format(lines[:100])
        
        # Parse each line
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            
            entry = self._parse_line(line, i + 1, log_format)
            entries.append(entry)
        
        # Build text representation
        full_text = self._entries_to_text(entries)
        
        # Create pages by grouping entries
        pages = self._group_entries_into_pages(entries)
        
        # Analyze log content
        analysis = self._analyze_logs(entries)
        
        parse_time = int((time.time() - start_time) * 1000)
        
        return ParsedDocument(
            full_text=full_text,
            pages=pages,
            filename=filename,
            file_type="log",
            file_size=len(content),
            page_count=len(pages),
            metadata={
                "log_format": log_format,
                "total_entries": len(entries),
                "analysis": analysis
            },
            parse_time_ms=parse_time
        )
    
    def _detect_format(self, sample_lines: List[str]) -> str:
        """Detect log format from sample lines."""
        format_scores = {fmt: 0 for fmt in self.PATTERNS.keys()}
        
        for line in sample_lines:
            if not line.strip():
                continue
            
            # Check JSON format
            try:
                json.loads(line)
                return "json"
            except (json.JSONDecodeError, ValueError):
                pass
            
            # Check regex patterns
            for fmt, pattern in self.PATTERNS.items():
                if pattern.match(line):
                    format_scores[fmt] += 1
        
        # Return format with highest score
        best_format = max(format_scores, key=format_scores.get)
        return best_format if format_scores[best_format] > 0 else "generic"
    
    def _parse_line(self, line: str, line_num: int, log_format: str) -> LogEntry:
        """Parse a single log line."""
        # Try JSON parsing
        if log_format == "json":
            try:
                data = json.loads(line)
                return LogEntry(
                    timestamp=self._parse_timestamp(data.get("timestamp") or data.get("time")),
                    level=data.get("level") or data.get("severity"),
                    message=data.get("message") or data.get("msg") or str(data),
                    raw=line,
                    metadata=data,
                    line_number=line_num
                )
            except (json.JSONDecodeError, ValueError):
                pass
        
        # Try regex pattern
        if log_format in self.PATTERNS:
            match = self.PATTERNS[log_format].match(line)
            if match:
                groups = match.groupdict()
                return LogEntry(
                    timestamp=self._parse_timestamp(groups.get("timestamp")),
                    level=groups.get("level"),
                    message=groups.get("message") or groups.get("url") or line,
                    raw=line,
                    metadata=groups,
                    line_number=line_num
                )
        
        # Fallback: raw line
        return LogEntry(
            timestamp=None,
            level=self._extract_level(line),
            message=line,
            raw=line,
            metadata={},
            line_number=line_num
        )
    
    def _parse_timestamp(self, ts_str: Optional[str]) -> Optional[datetime]:
        """Parse timestamp string to datetime."""
        if not ts_str:
            return None
        
        formats = [
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%d/%b/%Y:%H:%M:%S %z",
            "%b %d %H:%M:%S",
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(ts_str.strip(), fmt)
            except ValueError:
                continue
        
        return None
    
    def _extract_level(self, line: str) -> Optional[str]:
        """Extract log level from line."""
        levels = ["DEBUG", "INFO", "WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"]
        line_upper = line.upper()
        
        for level in levels:
            if level in line_upper:
                return level
        
        return None
    
    def _entries_to_text(self, entries: List[LogEntry]) -> str:
        """Convert log entries to text representation."""
        lines = []
        for entry in entries:
            parts = []
            if entry.timestamp:
                parts.append(entry.timestamp.isoformat())
            if entry.level:
                parts.append(f"[{entry.level}]")
            parts.append(entry.message)
            lines.append(" ".join(parts))
        
        return "\n".join(lines)
    
    def _group_entries_into_pages(
        self,
        entries: List[LogEntry],
        entries_per_page: int = 100
    ) -> List[PageContent]:
        """Group log entries into pages."""
        pages = []
        
        for i in range(0, len(entries), entries_per_page):
            page_entries = entries[i:i + entries_per_page]
            content = "\n".join(e.raw for e in page_entries)
            
            pages.append(PageContent(
                page_number=len(pages) + 1,
                content=content,
                metadata={
                    "start_line": page_entries[0].line_number,
                    "end_line": page_entries[-1].line_number,
                    "entry_count": len(page_entries)
                }
            ))
        
        return pages
    
    def _analyze_logs(self, entries: List[LogEntry]) -> Dict[str, Any]:
        """Analyze log entries for insights."""
        level_counts = {}
        timestamps = []
        
        for entry in entries:
            # Count levels
            level = entry.level or "UNKNOWN"
            level_counts[level] = level_counts.get(level, 0) + 1
            
            # Collect timestamps
            if entry.timestamp:
                timestamps.append(entry.timestamp)
        
        analysis = {
            "level_distribution": level_counts,
            "total_entries": len(entries),
            "error_count": level_counts.get("ERROR", 0) + level_counts.get("CRITICAL", 0) + level_counts.get("FATAL", 0)
        }
        
        # Time range
        if timestamps:
            analysis["time_range"] = {
                "start": min(timestamps).isoformat(),
                "end": max(timestamps).isoformat()
            }
        
        return analysis
