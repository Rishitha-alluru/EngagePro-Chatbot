import wikipedia
import requests
import json
import time
import hashlib
import pickle
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import re

from config import WikipediaConfig, SafetyConfig
from typing import Any
import numpy as np


@dataclass
class WikipediaResult:
    """Data class for Wikipedia search results"""
    title: str
    summary: str
    url: str
    pageid: int
    confidence: float
    timestamp: str
    categories: List[str]
    
    def to_dict(self) -> Dict:
        return {
            "title": self.title,
            "summary": self.summary,
            "url": self.url,
            "pageid": self.pageid,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "categories": self.categories
        }


class WikipediaCache:
    """Cache for Wikipedia results"""
    
    def __init__(self, cache_file: str = "data/wikipedia_cache.pkl"):
        self.cache_file = cache_file
        self.cache: Dict[str, Tuple[List[WikipediaResult], str]] = {}
        self.load_cache()
    
    def _get_cache_key(self, query: str) -> str:
        """Generate cache key from query"""
        return hashlib.md5(query.lower().encode()).hexdigest()
    
    def get(self, query: str) -> Optional[List[WikipediaResult]]:
        """Get cached results if not expired"""
        cache_key = self._get_cache_key(query)
        
        if cache_key in self.cache:
            results, timestamp_str = self.cache[cache_key]
            timestamp = datetime.fromisoformat(timestamp_str)
            
            # Check if cache is still valid
            if datetime.now() - timestamp < timedelta(seconds=WikipediaConfig.CACHE_DURATION):
                return results
        
        return None
    
    def set(self, query: str, results: List[WikipediaResult]):
        """Cache results"""
        cache_key = self._get_cache_key(query)
        self.cache[cache_key] = (results, datetime.now().isoformat())
        self.save_cache()
    
    def save_cache(self):
        """Save cache to disk"""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
        except Exception as e:
            print(f"⚠ Error saving Wikipedia cache: {e}")
    
    def load_cache(self):
        """Load cache from disk"""
        try:
            with open(self.cache_file, 'rb') as f:
                self.cache = pickle.load(f)
        except (FileNotFoundError, EOFError):
            self.cache = {}
        except Exception as e:
            print(f"⚠ Error loading Wikipedia cache: {e}")
            self.cache = {}


class QueryClassifier:
    """Classify queries to determine if Wikipedia is appropriate"""
    
    # EngagePro-specific topics that should NOT use Wikipedia
    COMPANY_TOPICS = {
        "engagepro", "engagepro ai", "innova", "innova bot", "innova chatbot",
        "cx transformer", "customer transformer", "engagepro app",
        "engagepro solutions", "engagepro products", "engagepro services",
        "engagepro contact", "engagepro pricing", "engagepro demo"
    }
    
    # Wikipedia-appropriate topics
    GENERAL_TOPICS = {
        "artificial intelligence", "machine learning", "natural language processing",
        "deep learning", "neural networks", "chatbot", "customer service",
        "technology", "software", "computer science", "data science",
        "business intelligence", "automation", "robotics"
    }
    
    @classmethod
    def classify_query(cls, query: str) -> Tuple[str, float]:
        """
        Classify query and return (category, confidence)
        Categories: "company", "general", "unknown"
        """
        query_lower = query.lower()
        
        # Check for company topics
        company_score = 0
        for topic in cls.COMPANY_TOPICS:
            if topic in query_lower:
                company_score += 1
        
        # Check for general topics
        general_score = 0
        for topic in cls.GENERAL_TOPICS:
            if topic in query_lower:
                general_score += 1
        
        # Check for question words that suggest Wikipedia
        question_words = {"what", "who", "when", "where", "why", "how", "explain", "define"}
        has_question_word = any(word in query_lower.split() for word in question_words)
        
        # Determine category
        if company_score > 0:
            return "company", min(1.0, company_score / 3)
        elif general_score > 0 and has_question_word:
            return "general", min(1.0, general_score / 3)
        else:
            return "unknown", 0.5


class WikipediaSearcher:
    """
    Wikipedia search integration with rate limiting and caching
    """
    
    def __init__(self):
        self.cache = WikipediaCache()
        self.last_request_time = 0
        self.request_count = 0
        
        # Configure Wikipedia API
        wikipedia.set_lang("en")
        wikipedia.set_rate_limiting(True)
        
        # User agent for requests
        wikipedia.set_user_agent("EngagePro-AI-Chatbot/1.0")
    
    def _rate_limit(self):
        """Implement rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        # Reset counter if more than a minute has passed
        if time_since_last > 60:
            self.request_count = 0
        
        # Enforce rate limit
        if self.request_count >= WikipediaConfig.REQUESTS_PER_MINUTE:
            sleep_time = 60 - time_since_last
            if sleep_time > 0:
                print(f"⚠ Rate limit reached, sleeping for {sleep_time:.1f} seconds")
                time.sleep(sleep_time)
                self.request_count = 0
        
        self.last_request_time = time.time()
        self.request_count += 1
    
    def search_wikipedia(self, query: str, max_results: int = WikipediaConfig.SEARCH_LIMIT) -> List[WikipediaResult]:
        """
        Search Wikipedia with caching and rate limiting
        """
        # Check cache first
        cached_results = self.cache.get(query)
        if cached_results:
            print(f"✓ Using cached Wikipedia results for: {query}")
            return cached_results
        
        # Apply rate limiting
        self._rate_limit()
        
        try:
            # Perform search
            search_results = wikipedia.search(query, results=max_results)
            print(f"✓ Wikipedia search for '{query}' returned {len(search_results)} results")
            
            results = []
            
            for title in search_results:
                try:
                    # Get page summary
                    page = wikipedia.page(title, auto_suggest=False)
                    
                    # Clean and truncate summary
                    summary = self._clean_summary(page.summary)
                    
                    # Calculate confidence based on relevance
                    confidence = self._calculate_confidence(query, title, summary)
                    
                    # Create result object
                    result = WikipediaResult(
                        title=page.title,
                        summary=summary,
                        url=page.url,
                        pageid=page.pageid,
                        confidence=confidence,
                        timestamp=datetime.now().isoformat(),
                        categories=page.categories[:5] if page.categories else []
                    )
                    
                    results.append(result)
                    
                    # Rate limiting between page fetches
                    time.sleep(0.1)
                    
                except wikipedia.exceptions.DisambiguationError as e:
                    # Handle disambiguation pages
                    print(f"⚠ Disambiguation for '{title}': {e.options[:3]}")
                    continue
                    
                except wikipedia.exceptions.PageError:
                    print(f"⚠ Page not found: {title}")
                    continue
                    
                except Exception as e:
                    print(f"⚠ Error fetching Wikipedia page '{title}': {e}")
                    continue
            
            # Sort by confidence
            results.sort(key=lambda x: x.confidence, reverse=True)
            
            # Cache results
            self.cache.set(query, results)
            
            return results
            
        except Exception as e:
            print(f"⚠ Error in Wikipedia search: {e}")
            return []
    
    def _clean_summary(self, summary: str) -> str:
        """Clean and truncate Wikipedia summary"""
        # Remove citations like [1], [2], etc.
        summary = re.sub(r'\[\d+\]', '', summary)
        
        # Remove extra whitespace
        summary = ' '.join(summary.split())
        
        # Truncate to max length
        if len(summary) > WikipediaConfig.MAX_SUMMARY_LENGTH:
            # Try to truncate at sentence boundary
            sentences = summary.split('. ')
            truncated = []
            current_length = 0
            
            for sentence in sentences:
                if current_length + len(sentence) + 1 <= WikipediaConfig.MAX_SUMMARY_LENGTH:
                    truncated.append(sentence)
                    current_length += len(sentence) + 1
                else:
                    break
            
            summary = '. '.join(truncated) + '.'
            
            # If still too long, hard truncate
            if len(summary) > WikipediaConfig.MAX_SUMMARY_LENGTH:
                summary = summary[:WikipediaConfig.MAX_SUMMARY_LENGTH - 3] + '...'
        
        return summary
    
    def _calculate_confidence(self, query: str, title: str, summary: str) -> float:
        """Calculate confidence score for Wikipedia result"""
        query_terms = set(query.lower().split())
        title_terms = set(title.lower().split())
        summary_terms = set(summary.lower().split())
        
        # Title matches
        title_match = len(query_terms.intersection(title_terms)) / max(len(query_terms), 1)
        
        # Summary matches
        summary_match = len(query_terms.intersection(summary_terms)) / max(len(query_terms), 1)
        
        # Combined score
        confidence = (title_match * 0.7) + (summary_match * 0.3)
        
        return min(confidence, 1.0)
    
    def format_results(self, results: List[WikipediaResult]) -> str:
        """Format Wikipedia results for display"""
        if not results:
            return "I couldn't find relevant information on Wikipedia for that topic."
        
        formatted = []
        
        for i, result in enumerate(results[:3], 1):
            # Only include high-confidence results
            if result.confidence >= SafetyConfig.MIN_CONFIDENCE:
                source_info = f"**Source:** [Wikipedia - {result.title}]({result.url})  \n"
                confidence_info = f"**Confidence:** {result.confidence:.0%}  \n"
                content = f"**Information:** {result.summary}"
                
                formatted.append(f"{i}. {source_info}{confidence_info}{content}\n")
        
        if formatted:
            header = "Here's what I found from Wikipedia:\n\n"
            return header + "\n---\n\n".join(formatted)
        else:
            return "I found some information, but it's not very confident. You might want to check the Wikipedia page directly for more details."


class WikipediaTool:
    """Main Wikipedia tool interface"""
    
    def __init__(self):
        self.searcher = WikipediaSearcher()
        self.classifier = QueryClassifier()
    
    def should_use_wikipedia(self, query: str) -> Tuple[bool, str, float]:
        """
        Determine if Wikipedia should be used for this query
        Returns: (should_use, category, confidence)
        """
        category, confidence = self.classifier.classify_query(query)
        
        # Use Wikipedia for general queries with reasonable confidence
        should_use = (category == "general" and confidence >= 0.3)
        
        return should_use, category, confidence
    
    def search(self, query: str) -> Dict[str, Any]:
        """
        Search Wikipedia and return formatted results
        """
        should_use, category, confidence = self.should_use_wikipedia(query)
        
        if not should_use:
            return {
                "content": "",
                "sources": [],
                "confidence": confidence,
                "category": category,
                "should_use": False
            }
        
        # Perform search
        results = self.searcher.search_wikipedia(query)
        
        if not results:
            return {
                "content": "",
                "sources": [],
                "confidence": 0.0,
                "category": category,
                "should_use": True
            }
        
        # Format results
        content = self.searcher.format_results(results)
        
        # Extract sources
        sources = [f"Wikipedia: {result.title}" for result in results[:3]]
        
        # Calculate average confidence
        avg_confidence = np.mean([r.confidence for r in results]) if results else 0.0
        
        return {
            "content": content,
            "sources": sources,
            "confidence": float(avg_confidence),
            "category": category,
            "should_use": True,
            "raw_results": [r.to_dict() for r in results[:3]]
        }


# Singleton instance
_wikipedia_tool = None

def get_wikipedia_tool():
    """Get singleton Wikipedia tool instance"""
    global _wikipedia_tool
    if _wikipedia_tool is None:
        _wikipedia_tool = WikipediaTool()
    return _wikipedia_tool


# Test function
def test_wikipedia_search():
    """Test Wikipedia search functionality"""
    tool = get_wikipedia_tool()
    
    test_queries = [
        "artificial intelligence",
        "machine learning",
        "EngagePro company"
    ]
    
    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"Testing query: '{query}'")
        
        should_use, category, confidence = tool.should_use_wikipedia(query)
        print(f"Should use Wikipedia: {should_use}")
        print(f"Category: {category}, Confidence: {confidence:.2f}")
        
        if should_use:
            results = tool.search(query)
            print(f"Results confidence: {results['confidence']:.2f}")
            print(f"Number of sources: {len(results['sources'])}")
            
            # Print first 200 chars of content
            if results['content']:
                preview = results['content'][:200] + "..." if len(results['content']) > 200 else results['content']
                print(f"Preview: {preview}")
        
        time.sleep(1)  # Avoid rate limiting


if __name__ == "__main__":
    test_wikipedia_search()