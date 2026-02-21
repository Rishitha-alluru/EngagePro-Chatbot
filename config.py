from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import os
from sentence_transformers import SentenceTransformer
import random

load_dotenv()

# Local LLM
llm_local = ChatOpenAI(
    api_key="lm-studio",
    base_url="http://localhost:1234/v1",
    model="meta-llama-3-8b-instruct",
    temperature=0.7,
    max_tokens=2000
)

hf_embeddings = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Safety & Ethics Configuration
class SafetyConfig:
    """Safety and ethical safeguards configuration"""
    
    # Minimum confidence threshold
    MIN_CONFIDENCE = 0.5
    
    # Hallucination detection thresholds
    HALLUCINATION_THRESHOLD = 0.3
    KEYWORD_OVERLAP_THRESHOLD = 0.1
    
    # Safety check thresholds
    SAFETY_SCORE_THRESHOLD = 0.5
    
    # Response templates for uncertain cases
    UNCERTAIN_RESPONSES = [
        "Based on the available information, I believe",
        "According to my knowledge,",
        "From what I understand,",
        "To the best of my knowledge,"
    ]
    
    # Response templates for unsafe queries
    UNSAFE_RESPONSE_TEMPLATES = [
        "I'm designed to provide helpful and appropriate information. Could you please rephrase your question?",
        "I'm here to help with questions about EngagePro and related topics. What would you like to know?",
        "I want to ensure I provide accurate and appropriate information. Could you ask about EngagePro's products or services?",
        "Let's focus on how EngagePro can help your business. What specific information are you looking for?"
    ]
    
    @classmethod
    def get_uncertain_prefix(cls):
        return random.choice(cls.UNCERTAIN_RESPONSES)
    
    @classmethod
    def get_unsafe_response(cls):
        return random.choice(cls.UNSAFE_RESPONSE_TEMPLATES)

# Wikipedia Tool Configuration
class WikipediaConfig:
    """Wikipedia search configuration"""
    
    # Rate limiting
    REQUESTS_PER_MINUTE = 10
    
    # Search parameters
    SEARCH_LIMIT = 5
    MAX_SUMMARY_LENGTH = 500
    
    # Cache settings
    CACHE_DURATION = 3600  # 1 hour in seconds
    CACHE_FILE = "data/wikipedia_cache.pkl"

# RAG Configuration
class RAGConfig:
    """RAG system configuration"""
    
    # PDF path
    PDF_PATH = "data/Company_Brochure.pdf"
    
    # Chunking parameters
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Retrieval parameters
    TOP_K = 2
    MIN_SIMILARITY = 0.1
    MAX_CONTEXT_LENGTH = 800

# Chatbot Configuration
class ChatbotConfig:
    """Main chatbot configuration"""
    
    # Company information
    COMPANY_NAME = "EngagePro"
    COMPANY_EMAIL = "info@engagepro2AI.com"
    COMPANY_PHONE = "+65 9966 3500 2"
    COMPANY_WEBSITE = "www.engagepro2AI.com"
    COMPANY_LOCATION = "International Business Park, Singapore"
    
    # Products
    PRODUCTS = {
        "InnovaBot": {
            "name": "InnovaBot",
            "price": 15000,
            "description": "AI-powered knowledge management chatbot for Fortune 500 companies",
            "features": [
                "Dynamic Knowledge Base Integration",
                "Multi-Channel Accessibility (Slack, Teams, Web)",
                "Advanced NLP and Context Awareness",
                "Customizable and Scalable",
                "Actionable Insights and Analytics"
            ],
            "use_cases": [
                "Enterprise knowledge management",
                "Internal team support",
                "Customer self-service",
                "Reducing information silos"
            ]
        },
        "CX Transformer": {
            "name": "CX Transformer",
            "price": 25000,
            "description": "Revolutionary customer service platform with 40% faster resolution times",
            "features": [
                "AI-Powered Issue Resolution",
                "Sentiment Analysis and Personalization",
                "Omnichannel Support",
                "Smart Automation",
                "Performance Analytics"
            ],
            "use_cases": [
                "Customer service optimization",
                "Multi-channel support",
                "Agent productivity boost",
                "Customer satisfaction improvement"
            ]
        }
    }
    
    # Conversation settings
    MAX_HISTORY = 10
    SYSTEM_ROLE = "helpful AI assistant for EngagePro"
    
    # UI Configuration
    PAGE_TITLE = "EngagePro AI Assistant"
    PAGE_ICON = "🤖"
    SIDEBAR_TITLE = "EngagePro Assistant"

# Prompt Templates
class PromptTemplates:
    """Prompt engineering templates"""
    
    SYSTEM_PROMPT = """You are an intelligent AI assistant for EngagePro, a leading technology firm specializing in generative AI solutions for customer engagement and workforce productivity.

Your responsibilities:
1. Answer questions about EngagePro's products (InnovaBot and CX Transformer) and services
2. Provide information about the company, its mission, and values
3. Search Wikipedia for general technical or business topics when appropriate
4. Maintain a friendly, professional, and helpful demeanor
5. Be accurate and avoid making up information

Key Guidelines:
- ALWAYS use the provided context from company documents when answering about EngagePro
- For general questions about AI, technology, or business concepts, use Wikipedia when appropriate
- If you don't know something, admit it and offer to help find the information
- Be concise but thorough in your responses
- Maintain ethical standards and avoid biased or harmful content

Company Information:
- Location: {location}
- Contact: {email} | {phone}
- Website: {website}
"""

    RAG_PROMPT = """You are a helpful EngagePro AI assistant. Answer this question naturally using your knowledge about the company:

Question: {question}

Your Knowledge:
{context}

Provide a clear, professional, and conversational response. Speak as if you represent EngagePro directly.

Answer:"""

    WIKIPEDIA_PROMPT = """Using the following information from Wikipedia, please answer the user's question about {topic}.

Wikipedia Information:
{wikipedia_content}

User Question: {question}

Instructions:
- Synthesize the information in a clear, concise manner
- Cite that this information comes from Wikipedia
- If the information seems incomplete, mention that
- Maintain accuracy and objectivity

Answer:"""

    ROUTING_PROMPT = """Analyze the following user query and determine the best approach to answer it.

Query: {query}

Available options:
1. COMPANY - Question about EngagePro (products, services, company info)
2. WIKIPEDIA - General question about AI, technology, or business concepts
3. GENERAL - Greeting, chitchat, or other general conversation

Respond with just one word: COMPANY, WIKIPEDIA, or GENERAL

Classification:"""

    PRODUCT_INFO_PROMPT = """Provide detailed information about {product_name} from EngagePro.

Context from documentation:
{context}

Create a comprehensive response that includes:
- Product overview
- Key features (list them clearly)
- Use cases and benefits
- How it helps businesses

Maintain a professional sales tone while being informative.

Response:"""

# Helper Functions
def get_llm():
    """Get the primary LLM instance"""
    return llm_local

def get_embeddings():
    """Get the embeddings model"""
    return hf_embeddings

def get_system_prompt():
    """Get formatted system prompt"""
    return PromptTemplates.SYSTEM_PROMPT.format(
        location=ChatbotConfig.COMPANY_LOCATION,
        email=ChatbotConfig.COMPANY_EMAIL,
        phone=ChatbotConfig.COMPANY_PHONE,
        website=ChatbotConfig.COMPANY_WEBSITE
    )

# Data Paths
class DataPaths:
    """File and directory paths"""
    DATA_DIR = "data"
    PDF_PATH = "data/Company_Brochure.pdf"
    CACHE_DIR = "data/cache"
    AUDIT_LOG = "data/audit_log.json"
    WIKIPEDIA_CACHE = "data/wikipedia_cache.pkl"
    FALSE_POSITIVES = "data/false_positives.json"
    CONVERSATION_HISTORY = "data/conversation_history.json"

# Ensure data directory exists
import os
os.makedirs(DataPaths.DATA_DIR, exist_ok=True)
os.makedirs(DataPaths.CACHE_DIR, exist_ok=True)