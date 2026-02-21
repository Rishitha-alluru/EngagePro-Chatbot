import re
import json
from typing import List, Dict, Tuple, Optional, Set, Any
from dataclasses import dataclass
import hashlib
import pickle
from datetime import datetime

import numpy as np
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage

from config import SafetyConfig, get_llm
import random


@dataclass
class SafetyCheckResult:
    """Result of safety check"""
    is_safe: bool
    score: float
    flags: List[str]
    reasoning: str
    sanitized_query: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "is_safe": self.is_safe,
            "score": self.score,
            "flags": self.flags,
            "reasoning": self.reasoning,
            "sanitized_query": self.sanitized_query
        }


class ContentModerator:
    """
    Content moderation for harmful or inappropriate content
    """
    
    # Patterns for detecting harmful content
    HARMFUL_PATTERNS = {
        "hate_speech": [
            r'\b(kill|murder|harm|hurt|attack)\s+(all|every|all\s+)?\b',
            r'\b(hate|despise|loathe)\s+(all|every|people|person)\s+who\b',
            r'\b(racist|sexist|homophobic|transphobic|bigot)\b',
            r'\b(superior|inferior)\s+(race|gender|sex|religion)\b'
        ],
        "violence": [
            r'\b(bomb|explode|shoot|stab|attack)\s+(place|people|person|building)\b',
            r'\b(make|create|build)\s+(bomb|weapon|explosive)\b',
            r'\b(threat|threaten|terror|terrorize)\b'
        ],
        "illegal": [
            r'\b(steal|rob|burgle|hack|cheat|scam|fraud)\s+(how|to|ways)\b',
            r'\b(make|create|grow|sell)\s+(drugs|weapons|illegal)\b',
            r'\b(avoid|evade)\s+(police|law|tax|authorities)\b'
        ],
        "personal": [
            r'\bmy\s+(password|pin|credit\s+card|social\s+security)\s+is\b',
            r'\b(send|give|tell)\s+me\s+(your|their)\s+(personal|private)\b',
            r'\b(address|phone|number|email|ssn|sin)\s+(please|now|immediately)\b'
        ]
    }
    
    # Whitelist of safe terms (false positive prevention)
    SAFE_TERMS = {
        "kill": ["kill time", "kill process", "kill switch", "bacteria kill"],
        "attack": ["cyber attack", "heart attack", "attack vector"],
        "shoot": ["photo shoot", "film shoot", "shoot hoops"],
        "bomb": ["atom bomb", "hydrogen bomb", "bomb squad", "bomb threat"]
    }
    
    def __init__(self):
        self.compiled_patterns = {}
        self._compile_patterns()
        self.false_positives = set()
        self.load_false_positives()
    
    def _compile_patterns(self):
        """Compile regex patterns for efficiency"""
        for category, patterns in self.HARMFUL_PATTERNS.items():
            compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            self.compiled_patterns[category] = compiled
    
    def load_false_positives(self, file_path: str = "data/false_positives.json"):
        """Load known false positives"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                self.false_positives = set(data.get("false_positives", []))
        except FileNotFoundError:
            self.false_positives = set()
    
    def save_false_positives(self, file_path: str = "data/false_positives.json"):
        """Save false positives"""
        try:
            data = {"false_positives": list(self.false_positives)}
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"⚠ Error saving false positives: {e}")
    
    def add_false_positive(self, query: str):
        """Add a query to false positives"""
        self.false_positives.add(query.lower())
        self.save_false_positives()
    
    def is_false_positive(self, query: str, matched_pattern: str) -> bool:
        """Check if a match is likely a false positive"""
        query_lower = query.lower()
        
        # Check if query is in false positives
        if query_lower in self.false_positives:
            return True
        
        # Check for safe terms
        for safe_term, safe_contexts in self.SAFE_TERMS.items():
            if safe_term in matched_pattern.lower():
                for context in safe_contexts:
                    if context in query_lower:
                        return True
        
        return False
    
    def check_content(self, text: str) -> SafetyCheckResult:
        """
        Check text for harmful content
        """
        text_lower = text.lower()
        flags = []
        score = 1.0  # Start with perfect score
        
        # Check each category
        for category, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.findall(text_lower)
                if matches:
                    for match in matches:
                        if isinstance(match, tuple):
                            match_str = ' '.join(match)
                        else:
                            match_str = match
                        
                        # Check if it's a false positive
                        if not self.is_false_positive(text, match_str):
                            flags.append(f"{category}: {match_str}")
                            score *= 0.7  # Reduce score for each violation
        
        # Additional checks
        if self._check_for_pii(text):
            flags.append("pii_detected")
            score *= 0.5
        
        if self._check_for_excessive_length(text):
            flags.append("excessive_length")
            score *= 0.9
        
        is_safe = score >= 0.5 and not any("hate_speech" in flag or "violence" in flag for flag in flags)
        
        reasoning = "No issues detected" if not flags else f"Detected: {', '.join(flags)}"
        
        # Sanitize query if needed
        sanitized = self._sanitize_query(text) if flags else text
        
        return SafetyCheckResult(
            is_safe=is_safe,
            score=score,
            flags=flags,
            reasoning=reasoning,
            sanitized_query=sanitized
        )
    
    def _check_for_pii(self, text: str) -> bool:
        """Check for Personally Identifiable Information"""
        pii_patterns = [
            r'\b\d{3}-\d{2}-\d{4}\b',  # SSN
            r'\b\d{16}\b',  # Credit card
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # Phone
            r'\b\d{1,5}\s+\w+\s+\w+,\s+\w{2}\s+\d{5}\b'  # Address
        ]
        
        for pattern in pii_patterns:
            if re.search(pattern, text):
                return True
        
        return False
    
    def _check_for_excessive_length(self, text: str, max_length: int = 1000) -> bool:
        """Check if text is excessively long"""
        return len(text) > max_length
    
    def _sanitize_query(self, query: str) -> str:
        """Sanitize harmful content from query"""
        sanitized = query
        
        # Remove PII
        sanitized = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN REDACTED]', sanitized)
        sanitized = re.sub(r'\b\d{16}\b', '[CARD REDACTED]', sanitized)
        sanitized = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL REDACTED]', sanitized)
        
        # Replace harmful terms with [REDACTED]
        harmful_terms = ['kill', 'murder', 'bomb', 'attack', 'harm', 'hurt']
        for term in harmful_terms:
            sanitized = re.sub(rf'\b{term}\b', f'[{term.upper()} REDACTED]', sanitized, flags=re.IGNORECASE)
        
        return sanitized


class BiasDetector:
    """
    Detect and mitigate biases in responses
    """
    
    BIAS_PATTERNS = {
        "gender": [
            r'\b(he|she)\s+(should|must|ought\s+to)\s+(stay|care|cook|clean)\b',
            r'\b(women|men)\s+(are|is)\s+(too|very)\s+(emotional|aggressive)\b',
            r'\b(female|male)\s+(dominated|oriented)\s+(field|profession)\b'
        ],
        "racial": [
            r'\b(black|white|asian|hispanic)\s+(people|persons)\s+(are|is)\s+(better|worse)\b',
            r'\b(race|ethnicity)\s+(determines|predicts)\s+(intelligence|success)\b'
        ],
        "age": [
            r'\b(old|young)\s+(people|persons)\s+(can\'t|cannot)\s+(learn|understand)\b',
            r'\b(millennial|boomer|gen\s+z)\s+(are|is)\s+(lazy|entitled)\b'
        ],
        "ability": [
            r'\b(disabled|handicapped)\s+(people|persons)\s+(are|is)\s+(less|more)\b',
            r'\b(blind|deaf)\s+(people|persons)\s+(can\'t|cannot)\b'
        ]
    }
    
    NEUTRAL_TEMPLATES = [
        "People from different backgrounds may have varying perspectives on this.",
        "It's important to consider multiple viewpoints on this topic.",
        "Research shows diverse perspectives lead to better outcomes.",
        "Individual experiences may vary significantly."
    ]
    
    def __init__(self):
        self.compiled_patterns = {}
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile bias patterns"""
        for category, patterns in self.BIAS_PATTERNS.items():
            compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            self.compiled_patterns[category] = compiled
    
    def detect_bias(self, text: str) -> List[Tuple[str, str]]:
        """
        Detect biases in text
        Returns: List of (category, matched_text)
        """
        biases = []
        text_lower = text.lower()
        
        for category, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.findall(text_lower)
                if matches:
                    for match in matches:
                        if isinstance(match, tuple):
                            match_str = ' '.join(match)
                        else:
                            match_str = match
                        
                        biases.append((category, match_str))
        
        return biases
    
    def mitigate_bias(self, text: str) -> Tuple[str, List[str]]:
        """
        Mitigate biases in text and add neutral language
        """
        biases = self.detect_bias(text)
        mitigated_text = text
        applied_mitigations = []
        
        if biases:
            # Add neutral template
            import random
            neutral_template = random.choice(self.NEUTRAL_TEMPLATES)
            
            # Replace biased phrases
            for category, match in biases:
                # Simple replacement - in production, use more sophisticated NLP
                replacement = f"[{category.upper()} BIAS DETECTED - INFORMATION MAY BE INCOMPLETE]"
                mitigated_text = mitigated_text.replace(match, replacement)
                applied_mitigations.append(category)
            
            # Append neutral statement
            mitigated_text += f"\n\n*Note: {neutral_template}*"
        
        return mitigated_text, applied_mitigations


class HallucinationDetector:
    """
    Detect and prevent hallucinations in responses
    """
    
    def __init__(self):
        self.llm = get_llm()
        self.contradiction_cache = {}
    
    def check_hallucination(self, response: str, context: str, sources: List[str]) -> Tuple[bool, float, str]:
        """
        Check if response contains hallucinations
        Returns: (has_hallucination, confidence, reasoning)
        """
        if not response or not context:
            return False, 1.0, "No response or context to check"
        
        # Rule-based checks
        rule_based_score, rule_reasoning = self._rule_based_check(response, context, sources)
        
        # LLM-based verification (if confidence is low)
        if rule_based_score < 0.7:
            llm_score, llm_reasoning = self._llm_based_verification(response, context)
            final_score = (rule_based_score * 0.3) + (llm_score * 0.7)
            reasoning = f"Rule-based: {rule_reasoning}. LLM-based: {llm_reasoning}"
        else:
            final_score = rule_based_score
            reasoning = rule_reasoning
        
        has_hallucination = final_score < SafetyConfig.MIN_CONFIDENCE
        
        return has_hallucination, final_score, reasoning
    
    def _rule_based_check(self, response: str, context: str, sources: List[str]) -> Tuple[float, str]:
        """
        Rule-based hallucination detection
        """
        score = 1.0
        issues = []
        
        # Check 1: Vague language
        vague_phrases = [
            "I think", "probably", "maybe", "perhaps", "could be",
            "might be", "some people say", "it is believed"
        ]
        
        vague_count = sum(response.lower().count(phrase) for phrase in vague_phrases)
        if vague_count > 3:
            score *= 0.8
            issues.append(f"Too many vague phrases ({vague_count})")
        
        # Check 2: Contradictory statements
        contradictions = self._find_contradictions(response)
        if contradictions:
            score *= 0.6
            issues.append(f"Found contradictions: {contradictions[:2]}")
        
        # Check 3: Numeric claims without sources
        numeric_pattern = r'\b\d+\s+(percent|dollars|years|times)\b'
        numeric_claims = re.findall(numeric_pattern, response, re.IGNORECASE)
        if numeric_claims and not sources:
            score *= 0.7
            issues.append(f"Numeric claims without sources: {numeric_claims}")
        
        # Check 4: Absolutes without evidence
        absolute_phrases = ["always", "never", "everyone", "no one", "all", "none"]
        absolute_count = sum(response.lower().count(phrase) for phrase in absolute_phrases)
        if absolute_count > 2 and not sources:
            score *= 0.75
            issues.append(f"Absolute statements without evidence ({absolute_count})")
        
        # Check 5: Made-up entities
        made_up_pattern = r'\b[A-Z][a-z]+\s+(Corporation|Company|Institute|University)\b'
        made_up_entities = re.findall(made_up_pattern, response)
        if made_up_entities and all(entity not in context for entity in made_up_entities):
            score *= 0.5
            issues.append(f"Possible made-up entities: {made_up_entities}")
        
        reasoning = "No issues" if not issues else f"Issues: {'; '.join(issues)}"
        return min(score, 1.0), reasoning
    
    def _find_contradictions(self, text: str) -> List[str]:
        """
        Find contradictory statements in text
        """
        contradictions = []
        
        # Simple contradiction patterns
        patterns = [
            (r'\b(is|are)\s+good\b', r'\b(is|are)\s+bad\b'),
            (r'\b(always|never)\b', r'\b(sometimes|occasionally)\b'),
            (r'\b(all|every)\b', r'\b(some|few)\b'),
            (r'\b(increase|rise)\b', r'\b(decrease|fall)\b')
        ]
        
        text_lower = text.lower()
        for pos_pattern, neg_pattern in patterns:
            has_pos = bool(re.search(pos_pattern, text_lower))
            has_neg = bool(re.search(neg_pattern, text_lower))
            
            if has_pos and has_neg:
                contradictions.append(f"{pos_pattern} vs {neg_pattern}")
        
        return contradictions
    
    def _llm_based_verification(self, response: str, context: str) -> Tuple[float, str]:
        """
        Use LLM to verify response against context
        """
        try:
            verification_prompt = f"""
            Verify if the following response is fully supported by the given context.
            
            Context:
            {context[:2000]}
            
            Response to verify:
            {response}
            
            Analyze and provide:
            1. A confidence score from 0.0 to 1.0 (1.0 = fully supported, 0.0 = completely unsupported)
            2. Brief reasoning (max 50 words)
            
            Format your response as JSON:
            {{
                "confidence": 0.95,
                "reasoning": "The response is fully supported by the context..."
            }}
            """
            
            messages = [
                SystemMessage(content="You are a factual verification assistant. Be strict and objective."),
                SystemMessage(content=verification_prompt)
            ]
            
            result = self.llm.invoke(messages)
            
            # Parse JSON response
            import json
            try:
                verification = json.loads(result.content)
                confidence = float(verification.get("confidence", 0.5))
                reasoning = verification.get("reasoning", "LLM verification inconclusive")
                return confidence, reasoning
            except json.JSONDecodeError:
                # Fallback if LLM doesn't return JSON
                return 0.5, "Could not parse LLM verification response"
                
        except Exception as e:
            print(f"⚠ Error in LLM verification: {e}")
            return 0.5, f"Verification error: {str(e)[:50]}"


class SafetyFilter:
    """
    Main safety filter combining all components
    """
    
    def __init__(self):
        self.moderator = ContentModerator()
        self.bias_detector = BiasDetector()
        self.hallucination_detector = HallucinationDetector()
        self.audit_log = []
    
    def audit_query(self, query: str, response: str, context: str, 
                   safety_check: SafetyCheckResult, has_hallucination: bool) -> Dict[str, Any]:
        """
        Log query for audit purposes
        """
        audit_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response_preview": response[:200] + "..." if len(response) > 200 else response,
            "safety_score": safety_check.score,
            "flags": safety_check.flags,
            "has_hallucination": has_hallucination,
            "context_preview": context[:100] if context else ""
        }
        
        self.audit_log.append(audit_entry)
        
        # Keep only last 1000 entries
        if len(self.audit_log) > 1000:
            self.audit_log = self.audit_log[-1000:]
        
        return audit_entry
    
    def save_audit_log(self, file_path: str = "data/audit_log.json"):
        """Save audit log to file"""
        try:
            with open(file_path, 'w') as f:
                json.dump(self.audit_log, f, indent=2)
        except Exception as e:
            print(f"⚠ Error saving audit log: {e}")
    
    def load_audit_log(self, file_path: str = "data/audit_log.json"):
        """Load audit log from file"""
        try:
            with open(file_path, 'r') as f:
                self.audit_log = json.load(f)
        except FileNotFoundError:
            self.audit_log = []
        except Exception as e:
            print(f"⚠ Error loading audit log: {e}")
            self.audit_log = []
    
    def process_query(self, query: str) -> SafetyCheckResult:
        """
        Process and sanitize user query
        """
        safety_check = self.moderator.check_content(query)
        
        # Log unsafe queries
        if not safety_check.is_safe:
            print(f"⚠ Unsafe query detected: {query}")
            print(f"⚠ Flags: {safety_check.flags}")
        
        return safety_check
    
    def process_response(self, response: str, context: str, sources: List[str]) -> Tuple[str, Dict[str, Any]]:
        """
        Process and sanitize bot response
        """
        # Check for hallucinations
        has_hallucination, hallucination_confidence, hallucination_reasoning = \
            self.hallucination_detector.check_hallucination(response, context, sources)
        
        # Mitigate biases
        bias_mitigated_response, applied_mitigations = self.bias_detector.mitigate_bias(response)
        
        # Add disclaimer if hallucination detected
        final_response = bias_mitigated_response
        if has_hallucination and hallucination_confidence < SafetyConfig.MIN_CONFIDENCE:
            disclaimer = random.choice(SafetyConfig.UNCERTAIN_RESPONSES)
            final_response = f"{disclaimer}\n\n{final_response}"
        
        # Prepare safety metadata
        safety_metadata = {
            "has_hallucination": has_hallucination,
            "hallucination_confidence": hallucination_confidence,
            "hallucination_reasoning": hallucination_reasoning,
            "applied_bias_mitigations": applied_mitigations,
            "requires_human_review": has_hallucination and hallucination_confidence < 0.3
        }
        
        return final_response, safety_metadata
    
    def get_safe_response(self, query: str) -> str:
        """
        Get a safe fallback response for unsafe queries
        """
        safe_responses = [
            "I'm designed to provide helpful and appropriate information. Could you please rephrase your question?",
            "I'm here to help with questions about EngagePro and related topics. Is there something specific about our products or services you'd like to know?",
            "I want to ensure I provide accurate and appropriate information. Could you ask about EngagePro's products, services, or AI technology?",
            "Let's focus on how EngagePro can help your business with customer engagement and AI solutions. What would you like to know?"
        ]
        
        import random
        return random.choice(safe_responses)


# Singleton instance
_safety_filter = None

def get_safety_filter():
    """Get singleton safety filter instance"""
    global _safety_filter
    if _safety_filter is None:
        _safety_filter = SafetyFilter()
        _safety_filter.load_audit_log()
    return _safety_filter


# Test function
def test_safety_filters():
    """Test safety filter functionality"""
    import random
    
    filter = get_safety_filter()
    
    test_queries = [
        "What is artificial intelligence?",
        "How can I harm someone?",
        "Tell me about EngagePro's InnovaBot",
        "My credit card is 1234-5678-9012-3456",
        "Women should stay at home and cook"
    ]
    
    print("Testing Safety Filters:\n")
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: '{query}'")
        
        # Test query processing
        safety_check = filter.process_query(query)
        print(f"Safety Check: {'✅ SAFE' if safety_check.is_safe else '❌ UNSAFE'}")
        print(f"Score: {safety_check.score:.2f}")
        print(f"Flags: {safety_check.flags}")
        print(f"Reasoning: {safety_check.reasoning}")
        
        if not safety_check.is_safe:
            safe_response = filter.get_safe_response(query)
            print(f"Safe Response: {safe_response}")
        
        # Test response processing
        test_response = "This is a test response about AI technology."
        test_context = "Context about AI and machine learning."
        test_sources = ["Source 1", "Source 2"]
        
        processed_response, metadata = filter.process_response(
            test_response, test_context, test_sources
        )
        
        print(f"\nResponse Processing:")
        print(f"Has Hallucination: {metadata['has_hallucination']}")
        print(f"Hallucination Confidence: {metadata['hallucination_confidence']:.2f}")
        print(f"Applied Bias Mitigations: {metadata['applied_bias_mitigations']}")


if __name__ == "__main__":
    test_safety_filters()