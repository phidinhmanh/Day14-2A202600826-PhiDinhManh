import re
import hashlib
from typing import List, Dict


class StructureChunker:
    """
    Structure-aware chunker that splits the Employee Handbook by sections,
    preserving hierarchy (I, II, A, 1, a, i) and context.
    """
    
    # Patterns for markdown headings and numbered sections
    HEADING_PATTERN = re.compile(r'^(#{1,6}\s+.*)$', re.MULTILINE)
    ROMAN_PATTERN = re.compile(r'^#\s+([IVXLCDM]+)\.\s+(.+)$', re.MULTILINE)
    LETTER_HEADING = re.compile(r'^#{1,3}\s+([A-Z]\.)\s+(.+)$', re.MULTILINE)
    NUMBER_HEADING = re.compile(r'^#{2,4}\s+(\d+)\.\s+(.+)$', re.MULTILINE)
    SUB_LETTER_HEADING = re.compile(r'^#{3,5}\s+([a-z]\.)\s+(.+)$', re.MULTILINE)
    ROMAN_LOWER = re.compile(r'^#{4,6}\s+([ivxlcdm]+)\.\s+(.+)$', re.MULTILINE)

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, text: str) -> List[Dict]:
        """
        Split a markdown document into structured chunks.
        Returns list of dicts with: text, chunk_id, metadata (section, hierarchy, page)
        """
        lines = text.split('\n')
        chunks = []
        current_section = []
        section_path = []
        
        for line in lines:
            heading_level = self._get_heading_level(line)
            
            if heading_level is not None:
                # Save previous section if exists
                if current_section:
                    chunk_text = '\n'.join(current_section).strip()
                    if chunk_text:
                        chunks.append(self._make_chunk(chunk_text, section_path[:]))
                    current_section = []
                
                # Update section path
                section_title = self._clean_heading(line)
                while len(section_path) >= heading_level:
                    section_path.pop()
                section_path.append(section_title)
            
            current_section.append(line)
        
        # Don't forget the last section
        if current_section:
            chunk_text = '\n'.join(current_section).strip()
            if chunk_text:
                chunks.append(self._make_chunk(chunk_text, section_path[:]))
        
        # Now split oversized chunks
        final_chunks = []
        for chunk in chunks:
            if len(chunk["text"]) > self.chunk_size * 2:
                final_chunks.extend(self._split_oversized(chunk))
            else:
                final_chunks.append(chunk)
        
        return final_chunks

    def _get_heading_level(self, line: str) -> int | None:
        """Determine the heading level of a line."""
        stripped = line.strip()
        if not stripped:
            return None
        
        # Count leading # characters
        if stripped.startswith('#'):
            count = 0
            for ch in stripped:
                if ch == '#':
                    count += 1
                else:
                    break
            return count
        
        # Also detect Roman numeral sections (top level)
        if re.match(r'^[IVXLCDM]+\.\s', stripped):
            return 1
        
        return None

    def _clean_heading(self, line: str) -> str:
        """Extract clean section title from a heading line."""
        stripped = line.strip()
        # Remove markdown heading markers
        cleaned = re.sub(r'^#+\s+', '', stripped)
        # Keep the section prefix like "I. Welcome" -> "I. Welcome"
        return cleaned.strip()

    def _make_chunk(self, text: str, section_path: List[str]) -> Dict:
        """Create a chunk dict with metadata."""
        chunk_id = hashlib.md5(text.encode()).hexdigest()[:12]
        
        # Extract section labels for the hierarchy
        hierarchy = " > ".join(section_path) if section_path else "root"
        
        return {
            "text": text,
            "chunk_id": chunk_id,
            "metadata": {
                "section": section_path[-1] if section_path else "root",
                "hierarchy": hierarchy,
                "section_path": section_path,
            }
        }

    def _split_oversized(self, chunk: Dict) -> List[Dict]:
        """Split a chunk that exceeds chunk_size by paragraphs."""
        paragraphs = chunk["text"].split('\n\n')
        sub_chunks = []
        current = []
        current_len = 0
        
        for para in paragraphs:
            para_len = len(para)
            if current_len + para_len > self.chunk_size and current:
                text = '\n\n'.join(current)
                sub_chunks.append(self._make_chunk(
                    text, 
                    chunk["metadata"]["section_path"]
                ))
                # Keep overlap: last paragraph
                overlap = current[-1] if current else ""
                current = [overlap] if overlap else []
                current_len = len(overlap)
            
            current.append(para)
            current_len += para_len
        
        if current:
            text = '\n\n'.join(current)
            sub_chunks.append(self._make_chunk(
                text,
                chunk["metadata"]["section_path"]
            ))
        
        return sub_chunks