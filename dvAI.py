# AI-Enhanced Domestic Violence Assistance App

import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from geopy.geocoders import Nominatim
import time
import hashlib
from datetime import datetime, timedelta
import re
import json
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(
    page_title="AI Safe Support Hub",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better UI
st.markdown("""
<style>
.crisis-banner {
    background-color: #ff4b4b;
    color: white;
    padding: 10px;
    border-radius: 5px;
    text-align: center;
    margin-bottom: 20px;
}
.risk-high { background-color: #ffebee; border-left: 5px solid #f44336; padding: 10px; }
.risk-medium { background-color: #fff3e0; border-left: 5px solid #ff9800; padding: 10px; }
.risk-low { background-color: #e8f5e8; border-left: 5px solid #4caf50; padding: 10px; }
.chatbot-message { background-color: #f0f8ff; padding: 10px; border-radius: 10px; margin: 5px 0; }
.resource-card {
    border: 1px solid #ddd;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
    background-color: #f8f9fa;
}
.sentiment-positive { color: #28a745; }
.sentiment-negative { color: #dc3545; }
.sentiment-neutral { color: #6c757d; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'risk_assessment' not in st.session_state:
    st.session_state.risk_assessment = None
if 'form_data' not in st.session_state:
    st.session_state.form_data = {}

# Crisis keywords for NLP detection
CRISIS_KEYWORDS = [
    'kill', 'die', 'suicide', 'hurt me', 'end it', 'can\'t take',
    'weapon', 'gun', 'knife', 'threat', 'going to hurt',
    'emergency', 'help me', 'scared', 'hiding', 'danger'
]

ESCALATION_INDICATORS = [
    'getting worse', 'more violent', 'threatened to kill',
    'has weapons', 'controls money', 'won\'t let me leave',
    'follows me', 'tracking', 'isolated', 'no one believes'
]

# Enhanced resource data with safety ratings and success metrics
@st.cache_data
def load_enhanced_resources():
    return pd.DataFrame([
        {
            "name": "Safe Haven Shelter", 
            "address": "123 Main St, New York, NY",
            "phone": "(555) 123-4567",
            "lat": 40.7128, 
            "lon": -74.0060, 
            "type": "shelter",
            "hours": "24/7",
            "website": "safehaven.org",
            "capacity": 25,
            "current_occupancy": 18,
            "safety_rating": 9.2,
            "success_rate": 0.87,
            "specialties": ["children", "legal_aid", "counseling"],
            "languages": ["english", "spanish"],
            "wait_time_days": 2
        },
        {
            "name": "Women's Health Center", 
            "address": "456 Oak Ave, New York, NY",
            "phone": "(555) 234-5678",
            "lat": 40.7138, 
            "lon": -74.0050, 
            "type": "health",
            "hours": "Mon-Fri 8AM-6PM",
            "website": "womenshealth.org",
            "capacity": 50,
            "current_occupancy": 30,
            "safety_rating": 8.8,
            "success_rate": 0.92,
            "specialties": ["trauma_counseling", "medical_care"],
            "languages": ["english", "spanish", "french"],
            "wait_time_days": 1
        },
        {
            "name": "Crisis Counseling Center", 
            "address": "789 Pine St, New York, NY",
            "phone": "(555) 345-6789",
            "lat": 40.7148, 
            "lon": -74.0040, 
            "type": "counseling",
            "hours": "24/7 Hotline",
            "website": "crisishelp.org",
            "capacity": 100,
            "current_occupancy": 45,
            "safety_rating": 9.5,
            "success_rate": 0.89,
            "specialties": ["crisis_intervention", "group_therapy", "children"],
            "languages": ["english", "spanish", "mandarin"],
            "wait_time_days": 0
        },
        {
            "name": "Legal Aid Society", 
            "address": "321 Elm St, New York, NY",
            "phone": "(555) 456-7890",
            "lat": 40.7118, 
            "lon": -74.0070, 
            "type": "legal",
            "hours": "Mon-Fri 9AM-5PM",
            "website": "legalaid.org",
            "capacity": 75,
            "current_occupancy": 60,
            "safety_rating": 8.9,
            "success_rate": 0.84,
            "specialties": ["restraining_orders", "custody", "divorce"],
            "languages": ["english", "spanish"],
            "wait_time_days": 7
        }
    ])

RESOURCES = load_enhanced_resources()

# 1. ENHANCED RISK ASSESSMENT SCORING
class RiskAssessmentEngine:
    def __init__(self):
        self.risk_factors = {
            'violence_escalation': 5,
            'weapon_access': 4,
            'threats_to_kill': 5,
            'strangulation': 4,
            'isolation': 3,
            'financial_control': 2,
            'substance_abuse': 2,
            'pregnancy': 3,
            'recent_separation': 4,
            'violation_of_orders': 3,
            'children_threatened': 4
        }
    
    def assess_risk(self, inputs, text_responses):
        risk_score = 0
        risk_factors_present = []
        
        # Analyze text responses for risk indicators
        combined_text = ' '.join([str(v) for v in text_responses.values() if v])
        combined_text = combined_text.lower()
        
        # Check for crisis keywords
        for keyword in CRISIS_KEYWORDS:
            if keyword in combined_text:
                risk_score += 3
                risk_factors_present.append(f"Crisis language detected: '{keyword}'")
        
        # Check for escalation indicators
        for indicator in ESCALATION_INDICATORS:
            if indicator in combined_text:
                risk_score += 4
                risk_factors_present.append(f"Escalation pattern: '{indicator}'")
        
        # Assess based on form inputs
        if inputs.get('felt_helped') == 'No':
            risk_score += 2
            risk_factors_present.append("Police response inadequate")
        
        if inputs.get('need_shelter'):
            risk_score += 3
            risk_factors_present.append("Immediate housing needs")
        
        if inputs.get('has_kids'):
            risk_score += 2
            risk_factors_present.append("Children present")
        
        if inputs.get('unemployed'):
            risk_score += 1
            risk_factors_present.append("Economic vulnerability")
        
        # Determine risk level
        if risk_score >= 12:
            risk_level = "HIGH"
            color_class = "risk-high"
            recommendation = "IMMEDIATE INTERVENTION REQUIRED"
        elif risk_score >= 6:
            risk_level = "MEDIUM"
            color_class = "risk-medium"
            recommendation = "Enhanced safety planning needed"
        else:
            risk_level = "LOW"
            color_class = "risk-low"
            recommendation = "Standard support protocols"
        
        return {
            'score': risk_score,
            'level': risk_level,
            'factors': risk_factors_present,
            'recommendation': recommendation,
            'color_class': color_class
        }

# 2. IMPROVED RESOURCE MATCHING ALGORITHM
class SmartResourceMatcher:
    def __init__(self, resources_df):
        self.resources = resources_df
    
    def calculate_match_score(self, user_profile, resource):
        score = 0
        
        # Distance factor (closer is better)
        if user_profile.get('lat') and user_profile.get('lon'):
            distance = geodesic(
                (user_profile['lat'], user_profile['lon']),
                (resource['lat'], resource['lon'])
            ).miles
            score += max(0, 50 - distance * 2)  # Max 50 points for distance
        
        # Availability factor
        availability = (resource['capacity'] - resource['current_occupancy']) / resource['capacity']
        score += availability * 20  # Max 20 points for availability
        
        # Safety rating factor
        score += resource['safety_rating'] * 2  # Max ~20 points
        
        # Success rate factor
        score += resource['success_rate'] * 15  # Max 15 points
        
        # Wait time factor (shorter is better)
        score += max(0, 10 - resource['wait_time_days'])  # Max 10 points
        
        # Specialty matching
        user_needs = []
        if user_profile.get('has_kids'): user_needs.append('children')
        if user_profile.get('need_legal'): user_needs.append('legal_aid')
        if user_profile.get('mental_health_concerns'): user_needs.append('trauma_counseling')
        
        specialty_matches = len(set(user_needs) & set(resource['specialties']))
        score += specialty_matches * 5  # 5 points per specialty match
        
        return score
    
    def find_best_matches(self, user_profile, need_types, top_n=3):
        matches = []
        
        for _, resource in self.resources.iterrows():
            if resource['type'] in need_types:
                match_score = self.calculate_match_score(user_profile, resource)
                resource_dict = resource.to_dict()
                resource_dict['match_score'] = match_score
                matches.append(resource_dict)
        
        # Sort by match score and return top N
        matches.sort(key=lambda x: x['match_score'], reverse=True)
        return matches[:top_n]

# 3. BASIC SENTIMENT ANALYSIS
class SentimentAnalyzer:
    def analyze_text(self, text):
        if not text or not text.strip():
            return {'sentiment': 'neutral', 'polarity': 0, 'confidence': 0}
        
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            sentiment = 'positive'
            color = 'sentiment-positive'
        elif polarity < -0.1:
            sentiment = 'negative'
            color = 'sentiment-negative'
        else:
            sentiment = 'neutral'
            color = 'sentiment-neutral'
        
        return {
            'sentiment': sentiment,
            'polarity': polarity,
            'confidence': abs(polarity),
            'color': color
        }
    
    def analyze_crisis_indicators(self, text):
        if not text:
            return False, []
        
        text_lower = text.lower()
        found_indicators = []
        
        for keyword in CRISIS_KEYWORDS:
            if keyword in text_lower:
                found_indicators.append(keyword)
        
        return len(found_indicators) > 0, found_indicators

# 4. INTELLIGENT CHATBOT INTEGRATION
class DVSupportChatbot:
    def __init__(self):
        self.responses = {
            'greeting': [
                "Hello, I'm here to help you find support and resources. How are you feeling today?",
                "Hi there. I understand you're looking for help. You're taking a brave step.",
                "Welcome. This is a safe space to talk about what you're going through."
            ],
            'crisis': [
                "🚨 I'm concerned about your safety. Please consider calling 911 if you're in immediate danger.",
                "Your safety is the priority. The National DV Hotline (1-800-799-7233) has trained counselors available 24/7.",
                "I'm here to help, but please reach out to emergency services if you need immediate assistance."
            ],
            'resources': [
                "I can help you find local resources. What type of support do you need most right now?",
                "There are many resources available. Let me help you find the right ones for your situation.",
                "Based on what you've shared, here are some resources that might help..."
            ],
            'emotional_support': [
                "What you're going through is difficult, and your feelings are valid.",
                "You're not alone in this. Many people have been through similar situations and found help.",
                "It takes courage to reach out for help. You're taking an important step."
            ]
        }
    
    def generate_response(self, user_message, context=None):
        sentiment_analyzer = SentimentAnalyzer()
        is_crisis, crisis_indicators = sentiment_analyzer.analyze_crisis_indicators(user_message)
        
        if is_crisis:
            return np.random.choice(self.responses['crisis'])
        
        sentiment = sentiment_analyzer.analyze_text(user_message)
        
        if 'resource' in user_message.lower() or 'help' in user_message.lower():
            return np.random.choice(self.responses['resources'])
        elif sentiment['sentiment'] == 'negative' and sentiment['confidence'] > 0.3:
            return np.random.choice(self.responses['emotional_support'])
        else:
            return np.random.choice(self.responses['greeting'])

# 5. PREDICTIVE FINANCIAL NEEDS MODEL
class FinancialNeedsPredictor:
    def __init__(self):
        # Simulated ML model - in production, this would be trained on historical data
        self.base_amounts = {
            'emergency': 500,
            'shelter': 800,
            'food': 300,
            'legal': 1200,
            'counseling': 600,
            'childcare': 700,
            'transportation': 200,
            'job_training': 1500
        }
        
        self.location_multipliers = {
            'new york': 1.5,
            'california': 1.4,
            'texas': 1.1,
            'florida': 1.0,
            'default': 1.0
        }
    
    def predict_needs(self, user_profile, duration_months=6):
        needs_breakdown = {}
        total_predicted = 0
        
        # Base emergency fund
        needs_breakdown['Emergency Fund'] = self.base_amounts['emergency']
        total_predicted += needs_breakdown['Emergency Fund']
        
        # Predict based on indicated needs
        if user_profile.get('need_shelter'):
            monthly_shelter = self.base_amounts['shelter']
            needs_breakdown['Housing Support'] = monthly_shelter * duration_months
            total_predicted += needs_breakdown['Housing Support']
        
        if user_profile.get('need_food'):
            monthly_food = self.base_amounts['food']
            needs_breakdown['Food Assistance'] = monthly_food * duration_months
            total_predicted += needs_breakdown['Food Assistance']
        
        if user_profile.get('mental_health_concerns'):
            needs_breakdown['Counseling Services'] = self.base_amounts['counseling']
            total_predicted += needs_breakdown['Counseling Services']
        
        if user_profile.get('has_kids'):
            needs_breakdown['Childcare Support'] = self.base_amounts['childcare'] * duration_months
            total_predicted += needs_breakdown['Childcare Support']
        
        if user_profile.get('unemployed'):
            needs_breakdown['Job Training/Search'] = self.base_amounts['job_training']
            total_predicted += needs_breakdown['Job Training/Search']
        
        # Apply location multiplier
        location = user_profile.get('location', 'default').lower()
        multiplier = self.location_multipliers.get(location, self.location_multipliers['default'])
        
        for key in needs_breakdown:
            needs_breakdown[key] = int(needs_breakdown[key] * multiplier)
        
        total_predicted = int(total_predicted * multiplier)
        
        return total_predicted, needs_breakdown

# 6. FORM AUTO-COMPLETION FEATURES
class FormAutoCompleter:
    def __init__(self):
        self.common_responses = {
            'police_response': [
                "They took a report but didn't seem to take it seriously",
                "Officer was helpful and provided resources",
                "Police said it was a civil matter",
                "They arrested the perpetrator",
                "Didn't respond to the call"
            ],
            'financial_use': [
                "Temporary housing/rent",
                "Food and basic necessities",
                "Transportation to get to work",
                "Legal fees for restraining order",
                "Childcare expenses",
                "Medical bills"
            ]
        }
    
    def get_suggestions(self, field_name, partial_text=""):
        if field_name in self.common_responses:
            if partial_text:
                # Filter suggestions based on partial text
                suggestions = [resp for resp in self.common_responses[field_name] 
                             if partial_text.lower() in resp.lower()]
                return suggestions
            return self.common_responses[field_name]
        return []

# 7. ADVANCED NLP FOR CRISIS DETECTION
class CrisisDetectionNLP:
    def __init__(self):
        self.urgent_patterns = [
            r'\b(kill|murder|die|suicide|end it all)\b',
            r'\b(gun|weapon|knife|hurt me)\b',
            r'\b(tonight|right now|immediately|emergency)\b',
            r'\b(can\'t take|give up|no hope)\b'
        ]
        
        self.severity_weights = {
            'immediate_danger': 10,
            'suicidal_ideation': 9,
            'weapon_mention': 8,
            'escalation': 6,
            'isolation': 4,
            'despair': 5
        }
    
    def analyze_crisis_level(self, text_inputs):
        if not text_inputs:
            return {'level': 'low', 'score': 0, 'triggers': []}
        
        combined_text = ' '.join([str(v) for v in text_inputs.values() if v]).lower()
        crisis_score = 0
        triggers = []
        
        # Check urgent patterns
        for pattern in self.urgent_patterns:
            matches = re.findall(pattern, combined_text)
            if matches:
                crisis_score += 8
                triggers.extend(matches)
        
        # Additional contextual analysis
        if any(word in combined_text for word in ['scared', 'afraid', 'terrified']):
            crisis_score += 3
            triggers.append('fear_indicators')
        
        if any(word in combined_text for word in ['alone', 'isolated', 'nobody']):
            crisis_score += 2
            triggers.append('isolation_indicators')
        
        # Determine crisis level
        if crisis_score >= 15:
            level = 'critical'
        elif crisis_score >= 8:
            level = 'high'
        elif crisis_score >= 4:
            level = 'medium'
        else:
            level = 'low'
        
        return {
            'level': level,
            'score': crisis_score,
            'triggers': list(set(triggers))
        }

# 8. GEOSPATIAL SAFETY ANALYSIS
class GeospatialSafetyAnalyzer:
    def __init__(self):
        # Mock crime data - in production, integrate with real crime APIs
        self.crime_data = {
            (40.7128, -74.0060): {'safety_score': 7.2, 'recent_incidents': 3},
            (40.7138, -74.0050): {'safety_score': 8.5, 'recent_incidents': 1},
            (40.7148, -74.0040): {'safety_score': 9.1, 'recent_incidents': 0},
        }
    
    def analyze_area_safety(self, lat, lon, radius_miles=1):
        # Find nearest crime data point
        min_distance = float('inf')
        nearest_data = None
        
        for crime_point, data in self.crime_data.items():
            distance = geodesic((lat, lon), crime_point).miles
            if distance < min_distance:
                min_distance = distance
                n
