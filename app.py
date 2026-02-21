"""
EngagePro AI Chatbot - Main Application
"""
import streamlit as st
import os
import sys
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json

# Import custom modules
from config import (
    ChatbotConfig, SafetyConfig, PromptTemplates,
    get_llm, get_system_prompt, DataPaths
)
from engagepro_rag import get_rag_system
from wikipedia_tool import get_wikipedia_tool
from safety_filters import get_safety_filter

# LangChain imports
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Page Configuration
st.set_page_config(
    page_title=ChatbotConfig.PAGE_TITLE,
    page_icon=ChatbotConfig.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
def load_custom_css():
    """Load custom CSS for enhanced UI"""
    st.markdown("""
    <style>
    /* Main container */
    .main {
        background-color: #f5f7fa;
    }
    
    /* Chat messages */
    .stChatMessage {
        background-color: white;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* User message */
    .stChatMessage[data-testid="user-message"] {
        background-color: #e3f2fd;
        border-left: 4px solid #2196F3;
    }
    
    /* Assistant message */
    .stChatMessage[data-testid="assistant-message"] {
        background-color: #f1f8e9;
        border-left: 4px solid #4CAF50;
    }
    
    /* Product cards */
    .product-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 10px 0;
        border: 2px solid #e0e0e0;
        transition: all 0.3s ease;
    }
    
    .product-card:hover {
        box-shadow: 0 8px 12px rgba(0,0,0,0.15);
        border-color: #2196F3;
        transform: translateY(-2px);
    }
    
    .product-title {
        color: #1976D2;
        font-size: 24px;
        font-weight: bold;
        margin-bottom: 10px;
    }
    
    .product-price {
        color: #4CAF50;
        font-size: 28px;
        font-weight: bold;
        margin: 15px 0;
    }
    
    .product-description {
        color: #555;
        font-size: 16px;
        line-height: 1.6;
        margin: 15px 0;
    }
    
    .feature-list {
        background: #f5f5f5;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #2196F3;
        color: white;
        border-radius: 5px;
        padding: 10px 25px;
        font-weight: bold;
        border: none;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: #1976D2;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background-color: #f8f9fa;
    }
    
    /* Metrics */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    /* Info boxes */
    .info-box {
        background-color: #e3f2fd;
        border-left: 4px solid #2196F3;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .success-box {
        background-color: #e8f5e9;
        border-left: 4px solid #4CAF50;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .warning-box {
        background-color: #fff3e0;
        border-left: 4px solid #FF9800;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Session State Initialization
def initialize_session_state():
    """Initialize all session state variables"""
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = get_rag_system()
        try:
            st.session_state.rag_system.load_pdf()
        except Exception as e:
            st.error(f"Error loading PDF: {e}")
    
    if 'wikipedia_tool' not in st.session_state:
        st.session_state.wikipedia_tool = get_wikipedia_tool()
    
    if 'safety_filter' not in st.session_state:
        st.session_state.safety_filter = get_safety_filter()
    
    if 'llm' not in st.session_state:
        st.session_state.llm = get_llm()
    
    if 'cart' not in st.session_state:
        st.session_state.cart = []
    
    if 'show_products' not in st.session_state:
        st.session_state.show_products = False
    
    if 'show_company_info' not in st.session_state:
        st.session_state.show_company_info = False
    
    if 'current_tab' not in st.session_state:
        st.session_state.current_tab = "💬 Chat"
    
    if 'query_count' not in st.session_state:
        st.session_state.query_count = 0
    
    if 'wikipedia_queries' not in st.session_state:
        st.session_state.wikipedia_queries = 0
    
    if 'company_queries' not in st.session_state:
        st.session_state.company_queries = 0


# Query Routing and Classification
def classify_query(query: str) -> Tuple[str, float]:
    """
    Classify user query to determine routing
    Returns: (category, confidence)
    Categories: 'company', 'wikipedia', 'general', 'product_purchase'
    """
    query_lower = query.lower()
    
    # Check for product purchase intent
    purchase_keywords = ['buy', 'purchase', 'pricing', 'price', 'cost', 'how much', 
                        'order', 'get', 'subscribe', 'demo']
    product_names = ['innovabot', 'cx transformer', 'innova', 'transformer']
    
    if any(kw in query_lower for kw in purchase_keywords):
        if any(prod in query_lower for prod in product_names) or any(kw in query_lower for kw in ['product', 'solution', 'tool']):
            return 'product_purchase', 0.9
    
    # Check for company-specific queries
    company_keywords = ['engagepro', 'innova', 'cx transformer', 'company', 
                       'contact', 'location', 'mission', 'vision', 'team']
    
    if any(kw in query_lower for kw in company_keywords):
        return 'company', 0.9
    
    # Check for Wikipedia-appropriate queries
    wiki_keywords = ['what is', 'what are', 'explain', 'define', 'who is', 
                    'history of', 'how does', 'why does']
    tech_topics = ['artificial intelligence', 'machine learning', 'nlp', 
                  'neural network', 'deep learning', 'chatbot', 'ai']
    
    has_wiki_keyword = any(kw in query_lower for kw in wiki_keywords)
    has_tech_topic = any(topic in query_lower for topic in tech_topics)
    
    if has_wiki_keyword and has_tech_topic:
        return 'wikipedia', 0.8
    
    # Check for general conversation
    general_keywords = ['hello', 'hi', 'hey', 'thank', 'bye', 'goodbye', 
                       'good morning', 'good afternoon', 'how are you']
    
    if any(kw in query_lower for kw in general_keywords):
        return 'general', 0.95
    
    # Default to company if uncertain
    return 'company', 0.5

# Response Generation Functions
def generate_company_response(query: str) -> str:
    """Generate response using RAG for company-specific queries"""
    
    # Get context from RAG
    rag_result = st.session_state.rag_system.get_context(query)
    context = rag_result['context']
    sources = rag_result['sources']
    confidence = rag_result['confidence']
    
    # Check if we have good context
    if not context or confidence < 0.2:
        return "I don't have specific information about that. Could you please ask about our products like InnovaBot or CX Transformer, or our company's mission and services?"
    
    # Create prompt with context - make it natural
    prompt = f"""Based on EngagePro's official information, please answer this question naturally and conversationally:

Question: {query}

Relevant Information:
{context}

Instructions:
- Provide a clear, natural response as if you're an EngagePro representative
- Use the information provided but make it conversational
- Don't mention "documents" or "brochures" - speak as if this is your company knowledge
- Be professional but friendly
- Keep it concise and helpful

Answer:"""
    
    # Generate response
    messages = [
        SystemMessage(content=get_system_prompt()),
        HumanMessage(content=prompt)
    ]
    
    response = st.session_state.llm.invoke(messages)
    answer = response.content
    
    # Check for hallucinations
    processed_answer, metadata = st.session_state.safety_filter.process_response(
        answer, context, sources
    )
    
    # Add confidence indicator if low
    if confidence < SafetyConfig.MIN_CONFIDENCE:
        prefix = SafetyConfig.get_uncertain_prefix()
        processed_answer = f"{prefix} {processed_answer}"
    
    return processed_answer

def generate_wikipedia_response(query: str) -> str:
    """Generate response using Wikipedia for general queries"""
    
    # Search Wikipedia
    wiki_result = st.session_state.wikipedia_tool.q(query)
    
    if not wiki_result['should_use'] or not wiki_result['content']:
        # Fall back to general knowledge
        return generate_general_response(query)
    
    # Format Wikipedia content
    wiki_content = wiki_result['content']
    sources = wiki_result['sources']
    
    # Create prompt with Wikipedia info
    prompt = PromptTemplates.WIKIPEDIA_PROMPT.format(
        topic=query,
        wikipedia_content=wiki_content,
        question=query
    )
    
    # Generate response
    messages = [
        SystemMessage(content=get_system_prompt()),
        HumanMessage(content=prompt)
    ]
    
    response = st.session_state.llm.invoke(messages)
    answer = response.content
    
    # Check for hallucinations
    processed_answer, metadata = st.session_state.safety_filter.process_response(
        answer, wiki_content, sources
    )
    
    # Add Wikipedia attribution
    processed_answer += f"\n\n*Information sourced from Wikipedia*"
    
    return processed_answer

def generate_general_response(query: str) -> str:
    """Generate response for general conversation"""
    
    messages = [
        SystemMessage(content=get_system_prompt()),
        HumanMessage(content=query)
    ]
    
    response = st.session_state.llm.invoke(messages)
    return response.content

def generate_product_response(query: str) -> str:
    """Generate response for product purchase queries"""
    
    query_lower = query.lower()
    
    # Determine which product
    if 'innovabot' in query_lower or 'innova' in query_lower:
        product_name = 'InnovaBot'
    elif 'cx' in query_lower or 'transformer' in query_lower:
        product_name = 'CX Transformer'
    else:
        # Show both products
        st.session_state.show_products = True
        return "I'd be happy to help you explore our products! Please check the **Products** section in the sidebar to view InnovaBot and CX Transformer with their features and pricing. You can also ask me specific questions about either product!"
    
    # Get product info from RAG
    rag_result = st.session_state.rag_system.get_context(f"{product_name} features pricing")
    context = rag_result['context']
    
    # Create detailed product response
    prompt = PromptTemplates.PRODUCT_INFO_PROMPT.format(
        product_name=product_name,
        context=context
    )
    
    messages = [
        SystemMessage(content=get_system_prompt()),
        HumanMessage(content=prompt)
    ]
    
    response = st.session_state.llm.invoke(messages)
    answer = response.content
    
    # Add pricing info
    product_info = ChatbotConfig.PRODUCTS[product_name]
    answer += f"\n\n**Pricing:** ${product_info['price']:,}\n\n"
    answer += "Would you like to add this to your cart or schedule a demo? Check out the **Products** section in the sidebar!"
    
    return answer

# Main Chat Function
def process_user_query(query: str) -> str:
    """
    Main function to process user query with routing, safety checks, and response generation
    """
    
    # Increment query counter
    st.session_state.query_count += 1
    
    # Safety check on query
    safety_check = st.session_state.safety_filter.process_query(query)
    
    if not safety_check.is_safe:
        return st.session_state.safety_filter.get_safe_response(query)
    
    # Classify query
    category, confidence = classify_query(query)
    
    # Update stats
    if category == 'wikipedia':
        st.session_state.wikipedia_queries += 1
    elif category == 'company':
        st.session_state.company_queries += 1
    
    # Route to appropriate handler
    try:
        if category == 'product_purchase':
            response = generate_product_response(query)
        elif category == 'company':
            response = generate_company_response(query)
        elif category == 'wikipedia':
            response = generate_wikipedia_response(query)
        else:  # general
            response = generate_general_response(query)
        
        # Final safety check on response
        if response:
            # Store in conversation history
            st.session_state.conversation_history.append({
                'query': query,
                'response': response,
                'category': category,
                'timestamp': datetime.now().isoformat()
            })
        
        return response
        
    except Exception as e:
        st.error(f"Error processing query: {e}")
        return "I apologize, but I encountered an error processing your request. Please try rephrasing your question or contact our support team."


# Product Display Functions

def display_product_card(product_name: str, product_info: Dict):
    """Display product card with features and purchase option"""
    
    st.markdown(f"""
    <div class="product-card">
        <div class="product-title">{product_info['name']}</div>
        <div class="product-price">${product_info['price']:,}</div>
        <div class="product-description">{product_info['description']}</div>
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("📋 Features", expanded=False):
        for feature in product_info['features']:
            st.markdown(f"• {feature}")
    
    with st.expander("💡 Use Cases", expanded=False):
        for use_case in product_info['use_cases']:
            st.markdown(f"• {use_case}")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button(f"🛒 Add to Cart", key=f"add_{product_name}"):
            if product_name not in st.session_state.cart:
                st.session_state.cart.append(product_name)
                st.success(f"✅ {product_name} added to cart!")
            else:
                st.info(f"ℹ️ {product_name} is already in your cart")
    
    with col2:
        if st.button(f"📅 Schedule Demo", key=f"demo_{product_name}"):
            st.info(f"📧 Please contact us at {ChatbotConfig.COMPANY_EMAIL} to schedule a demo!")
    
    with col3:
        if st.button(f"💬 Ask About This", key=f"ask_{product_name}"):
            # Switch to chat tab
            st.session_state.current_tab = "💬 Chat"
            st.session_state.show_products = False
            st.session_state.show_company_info = False
            
            # Add the query to messages
            query = f"Tell me more about {product_name}"
            st.session_state.messages.append({
                "role": "user",
                "content": query
            })
            
            # Generate response
            response = process_user_query(query)
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })
            
            st.rerun()


def display_products_section():
    """Display all products with purchase options"""
    
    st.markdown("## 🎯 Our Products")
    st.markdown("---")
    
    for product_name, product_info in ChatbotConfig.PRODUCTS.items():
        display_product_card(product_name, product_info)
        st.markdown("---")


def display_shopping_cart():
    """Display shopping cart"""
    
    st.markdown("## 🛒 Shopping Cart")
    
    if not st.session_state.cart:
        st.info("Your cart is empty. Browse our products above!")
        return
    
    total = 0
    for product_name in st.session_state.cart:
        product = ChatbotConfig.PRODUCTS[product_name]
        st.markdown(f"**{product_name}** - ${product['price']:,}")
        total += product['price']
    
    st.markdown(f"### Total: ${total:,}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear Cart"):
            st.session_state.cart = []
            st.rerun()
    
    with col2:
        if st.button("✅ Request Quote"):
            st.success(f"✅ Quote request sent! Our team will contact you at {ChatbotConfig.COMPANY_EMAIL}")
            st.balloons()

# Company Info Display
def display_company_info():
    """Display complete company information"""
    
    st.markdown("## 🏢 About EngagePro")
    
    st.markdown("""
    <div class="info-box">
        <h3>Company Vision</h3>
        <p>At EngagePro, we aspire to create a world where businesses can seamlessly connect with 
        their customers, delivering personalized experiences. Our app is crafted to foster meaningful 
        interactions, streamline processes, and elevate customer satisfaction.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🎯 Mission Statement")
    st.write("""
    At EngagePro, our mission goes beyond developing cutting-edge tools; it's about creating 
    meaningful change in how businesses operate and thrive. We are driven by a commitment to 
    empower organizations with transformative AI-driven solutions.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Key Achievements")
        st.write("✅ Developed InnovaBot - adopted by Fortune 500 companies")
        st.write("✅ CX Transformer reduces resolution times by 40%")
        st.write("✅ Recognized as top 10 AI startup in 2019")
        st.write("✅ 500+ professionals across development, support & sales")
        st.write("✅ Revenue: $50M (25% growth from previous year)")
    
    with col2:
        st.markdown("### 💡 Core Values")
        st.write("🔹 Innovation at the Core")
        st.write("🔹 Customer-Centric Design")
        st.write("🔹 Scalable Solutions")
        st.write("🔹 Human Empowerment")
        st.write("🔹 Ethical AI Practices")
    
    st.markdown("### 📞 Contact Information")
    st.info(f"""
    📧 **Email:** {ChatbotConfig.COMPANY_EMAIL}  
    📱 **Phone:** {ChatbotConfig.COMPANY_PHONE}  
    🌐 **Website:** {ChatbotConfig.COMPANY_WEBSITE}  
    📍 **Location:** {ChatbotConfig.COMPANY_LOCATION}
    """)
    
    st.markdown("### 🌐 Follow Us")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("[![Facebook](https://img.shields.io/badge/Facebook-1877F2?style=for-the-badge&logo=facebook&logoColor=white)](https://facebook.com/EngagePro2AI)")
    with col2:
        st.markdown("[![Twitter](https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white)](https://twitter.com/EngagePro2AIApp)")
    with col3:
        st.markdown("[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/company/EngagePro2AI)")

# Sidebar
def render_sidebar():
    """Render sidebar with all options"""
    
    with st.sidebar:
        st.title(ChatbotConfig.SIDEBAR_TITLE)
        st.markdown("---")
        
        # Navigation
        st.markdown("### 🧭 Navigation")
        
        # Use session state to track current tab
        if 'current_tab' not in st.session_state:
            st.session_state.current_tab = "💬 Chat"
        
        tab = st.radio(
            "Choose Section:",
            ["💬 Chat", "🎯 Products", "🏢 Company Info", "📊 Analytics"],
            key="navigation_radio",
            index=["💬 Chat", "🎯 Products", "🏢 Company Info", "📊 Analytics"].index(st.session_state.current_tab)
        )
        
        # Update current tab
        st.session_state.current_tab = tab
        
        st.markdown("---")
        
        if tab == "💬 Chat":
            st.session_state.show_products = False
            st.session_state.show_company_info = False
            
            st.markdown("### ⚙️ Chat Settings")
            
            # Clear chat button
            if st.button("🗑️ Clear Chat History"):
                st.session_state.messages = []
                st.session_state.conversation_history = []
                st.session_state.query_count = 0
                st.session_state.company_queries = 0
                st.session_state.wikipedia_queries = 0
                st.success("✅ Chat history cleared!")
                st.rerun()
            
            # Show stats
            st.markdown("### 📊 Session Stats")
            st.metric("Total Queries", st.session_state.query_count)
            st.metric("Company Queries", st.session_state.company_queries)
            st.metric("Wikipedia Queries", st.session_state.wikipedia_queries)
            
        elif tab == "🎯 Products":
            st.session_state.show_products = True
            st.session_state.show_company_info = False
            
        elif tab == "🏢 Company Info":
            st.session_state.show_company_info = True
            st.session_state.show_products = False
            
        elif tab == "📊 Analytics":
            st.session_state.show_products = False
            st.session_state.show_company_info = False
            
            st.markdown("### 📈 Usage Analytics")
            
            if st.session_state.conversation_history:
                # Category breakdown
                categories = [conv['category'] for conv in st.session_state.conversation_history]
                from collections import Counter
                category_counts = Counter(categories)
                
                for cat, count in category_counts.items():
                    st.metric(f"{cat.title()} Queries", count)
            else:
                st.info("No conversation data yet")
        
        st.markdown("---")
        
        # Shopping cart preview
        if st.session_state.cart:
            st.markdown("### 🛒 Cart")
            st.write(f"**Items:** {len(st.session_state.cart)}")
            total = sum(ChatbotConfig.PRODUCTS[p]['price'] for p in st.session_state.cart)
            st.write(f"**Total:** ${total:,}")
        
        st.markdown("---")
 
# Main App
def main():
    """Main application function"""
    
    # Initialize
    initialize_session_state()
    load_custom_css()
    
    # Render sidebar
    render_sidebar()
    
    # Main content area - respect current_tab
    current_tab = st.session_state.current_tab
    
    if current_tab == "🎯 Products" or st.session_state.show_products:
        # Products view
        display_products_section()
        if st.session_state.cart:
            display_shopping_cart()
    
    elif current_tab == "🏢 Company Info" or st.session_state.show_company_info:
        # Company info view
        display_company_info()
    
    elif current_tab == "📊 Analytics":
        # Analytics view
        st.title("📊 Analytics Dashboard")
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                label="Total Queries",
                value=st.session_state.query_count,
                delta=None
            )
        
        with col2:
            st.metric(
                label="Company Queries", 
                value=st.session_state.company_queries,
                delta=None
            )
        
        with col3:
            st.metric(
                label="Wikipedia Queries",
                value=st.session_state.wikipedia_queries,
                delta=None
            )
        
        st.markdown("---")
        
        if st.session_state.conversation_history:
            st.markdown("### 📈 Query Category Breakdown")
            
            categories = [conv['category'] for conv in st.session_state.conversation_history]
            from collections import Counter
            category_counts = Counter(categories)
            
            # Create a simple bar chart using metrics
            for cat, count in category_counts.items():
                percentage = (count / len(st.session_state.conversation_history)) * 100
                st.progress(percentage / 100, text=f"{cat.title()}: {count} queries ({percentage:.1f}%)")
        else:
            st.info("💡 Start chatting to see analytics!")
    
    else:  # Default to chat
        # Chat interface
        st.title("💬 EngagePro AI Assistant")
        st.markdown("*Your intelligent partner for customer engagement solutions*")
        st.markdown("---")
        
        # Welcome message
        if not st.session_state.messages:
            st.markdown("""
            <div class="info-box">
                <h3>👋 Welcome to EngagePro AI Assistant!</h3>
                <p>I can help you with:</p>
                <ul>
                    <li>🎯 Information about our products (InnovaBot & CX Transformer)</li>
                    <li>🏢 Company information, mission, and values</li>
                    <li>📚 General knowledge about AI, ML, and technology (via Wikipedia)</li>
                    <li>🛒 Product pricing and demos</li>
                </ul>
                <p><strong>Try asking:</strong> "Tell me about InnovaBot" or "What is machine learning?"</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask me anything about EngagePro or AI technology..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = process_user_query(prompt)
                    st.markdown(response)
            
            # Add assistant message
            st.session_state.messages.append({"role": "assistant", "content": response})
            
            # Rerun to update UI
            st.rerun()

if __name__ == "__main__":
    main()