from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet
import json
import requests
from dotenv import load_dotenv
import os
import logging
from typing import Any, Text, Dict, List
import geocoder


load_dotenv()
GEOAPIFY_API_KEY = os.getenv("GEOAPIFY_API_KEY")


# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Load health data with error handling
try:
    with open('disease_data.json', 'r', encoding='utf-8') as f:
        health_data = json.load(f)
except FileNotFoundError:
    logger.error("disease_data.json not found")
    health_data = []
except json.JSONDecodeError as e:
    logger.error(f"Error parsing disease_data.json: {e}")
    health_data = []

# Import translator with error handling
try:
    from .translator import translator_hi
    TRANSLATION_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Translation not available: {e}")
    TRANSLATION_AVAILABLE = False
    translator_hi = None


def say(dispatcher: CollectingDispatcher, tracker: Tracker, text: str):
    """Helper function to handle multilingual responses"""
    lang = (tracker.get_slot("language") or "en").lower()
    
    if lang == "hi" and TRANSLATION_AVAILABLE and translator_hi:
        try:
            text = translator_hi.translate(text)
        except Exception as e:
            logger.warning(f"Translation failed: {e}. Falling back to English.")
    
    dispatcher.utter_message(text=text)

class ActionSetLanguage(Action):
    """Action to set user's preferred language"""
    
    def name(self) -> Text:
        return "action_set_language"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        user_msg = tracker.latest_message.get('text', '').lower().strip()
        
        if user_msg in ['1', 'english']:
            language = "en"
            say(dispatcher, tracker, "Great! I'll communicate in English.")
        elif user_msg in ['2', 'हिंदी', 'hindi']:
            language = "hi"
            dispatcher.utter_message(text="बहुत बढ़िया! मैं हिंदी में बात करूंगा।")
        else:
            language = "en"  
            say(dispatcher, tracker, "I'll use English as default. You can change this anytime.")
        
        return [SlotSet("language", language)]
    
class ActionAskUserType(Action):
    def name(self) -> Text:
        return "action_ask_user_type"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        dispatcher.utter_message(response="utter_ask_user_type")
        return []

class ActionReportSymptoms(Action):
    def name(self):
        return "action_report_symptoms"

    def run(self, dispatcher, tracker, domain):
        user_msg = tracker.latest_message.get('text').lower()
        matched = []
        for disease in health_data:
            if any(symptom.strip() in user_msg for symptom in disease['symptoms'].lower().split(', ')):
                matched.append(disease)  

        if matched:
            messages = []
            for disease in matched:
                messages.append(
                    f"Disease: {disease['disease']}\n"
                    f"Symptoms: {disease['symptoms']}\n"
                    f"Precautions: {disease['precautions']}\n"
                    f"Home Remedies: {disease['home_remedies']}"
                )
            dispatcher.utter_message("\n\n".join(messages) + "\nPlease consult a doctor.")
        else:
            dispatcher.utter_message("No matching disease found. Please consult a doctor.")
        return []
    
    
class ActionGetDiseaseInfo(Action):
    """Get comprehensive disease information"""
    
    def name(self) -> Text:
        return "action_get_disease_info"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        entities = tracker.latest_message.get('entities', [])
        disease_name = None
        
        for entity in entities:
            if entity.get('entity') == 'disease':
                disease_name = entity.get('value', '').lower()
                break
        
        if not disease_name:
            say(dispatcher, tracker, "Please specify which disease you'd like information about.")
            return []
        
        for disease in health_data:
            if disease.get('disease', '').lower() == disease_name:
                message = (
                    f"🏥 **{disease['disease']}**\n\n"
                    f"📋 **Symptoms:** {disease.get('symptoms', 'N/A')}\n\n"
                    f"🛡️ **Precautions:** {disease.get('precautions', 'N/A')}\n\n"
                    f"🏠 **Home Remedies:** {disease.get('home_remedies', 'N/A')}\n\n"
                    f"⚠️ **Important: Please consult a doctor for proper diagnosis.**"
                )
                say(dispatcher, tracker, message)
                return []
        
        say(dispatcher, tracker, f"Sorry, I couldn't find information about '{disease_name}'. Please check the spelling or try another disease name.")
        return []


class ActionEmergencyContact(Action):
    def name(self) -> Text:
        return "action_emergency_contact"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        message = (
            "🚨 **Emergency Contacts:**\n\n"
            "🏥 Medical Emergency: 108\n"
            "🚑 Ambulance: 102\n"
            "👮 Police: 100\n"
            "🔥 Fire Service: 101\n\n"
            "⚠️ **For immediate medical emergencies, call 108 or visit the nearest hospital.**"
        )
        say(dispatcher, tracker, message)
        return []

class ActionHealthyDietRoutine(Action):
    def name(self) -> Text:
        return "action_healthy_diet_routine"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        
        message = (
            "🥗 **Healthy Diet Guidelines:**\n\n"
            "🍎 **Fruits & Vegetables:** 5-7 servings daily\n"
            "🌾 **Whole Grains:** Brown rice, wheat, oats\n"
            "🥛 **Proteins:** Lean meat, fish, legumes, dairy\n"
            "💧 **Water:** 8-10 glasses daily\n"
            "🥜 **Healthy Fats:** Nuts, seeds, olive oil\n\n"
            "❌ **Limit:** Processed foods, sugar, excessive salt"
        )
        say(dispatcher, tracker, message)
        return []


class ActionDailyHealthHabits(Action):
    def name(self):
        return "action_daily_health_habits"

    def run(self, dispatcher, tracker, domain):
        dispatcher.utter_message("Daily habits: Exercise, sleep 7-8 hours, hydrate, and maintain personal hygiene.")
        return []



class ActionNearbyHealthcare(Action):
    def name(self) -> str:
        return "action_nearby_healthcare"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: dict) -> list:

        try:
            '''g = geocoder.ip('me')
            latitude, longitude = g.latlng'''
            latitude = 26.839601789119893
            longitude = 75.56173582500153
        except Exception as e:
            dispatcher.utter_message(text=f"Could not determine your location. Error: {e}")
            return []

        try:
            url = "https://api.geoapify.com/v2/places"
            params = {
                "categories": "healthcare.hospital",
                "filter": f"circle:{longitude},{latitude},5000",
                "limit": 5,
                "apiKey": GEOAPIFY_API_KEY
            }

            response = requests.get(url, params=params).json()
            features = response.get("features", [])

            if not features:
                dispatcher.utter_message("No nearby hospitals found within 5 km.")
                return []

            message = "Here are some nearby hospitals:\n"
            for f in features:
                props = f.get("properties", {})
                name = props.get("name", "N/A")
                address = props.get("formatted", "N/A")
                lat = props.get("lat")
                lon = props.get("lon")
                maps_link = f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"
                message += f"\n🏥 {name}\n📍 {address}\n🌐 {maps_link}\n \n"

            dispatcher.utter_message(message)

        except Exception as e:
            dispatcher.utter_message(text=f"Error fetching hospitals: {e}")

        return []



class ActionFinancialAid(Action):
    def name(self):
        return "action_financial_aid"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: dict):
        
        response = (
            "Check out these government and NGO financial aid programs:\n"
            "- PM Jan Arogya Yojana: https://pmjay.gov.in/\n"
            "- Smile Foundation: https://www.smilefoundationindia.org/health//\n"
            "- Noor Health: https://noorahealth.org/\n"
            "- Local Social Welfare Schemes: Contact your district office."
        )
        
        dispatcher.utter_message(text=response)
        return []

class ActionHealthInsuranceInfo(Action):
    def name(self):
        return "action_health_insurance_info"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: dict):
        
        response = (
            "Here are some health insurance options you can check:\n"
            "- Star Health Insurance: https://www.starhealth.in/\n"
            "- National Insurance: https://nationalinsurance.nic.co.in/\n"
            "- NivaBupa: https://www.nivabupa.com/health-insurance-plans/get-quote.html?cid=S_Gen_Intent_E_Online&utm_campaign=Google_Search_Generic_Intent_New&utm_adgroup=Senior_Citizen_Plans&utm_term=senior%20citizen%20health%20insurance&utm_source=google&utm_medium=cpc&utm_campaign=Google_Search_Generic_Intent_New&utm_term=senior%20citizen%20health%20insurance&utm_content=Senior_Citizen_Plans&ef_id=CjwKCAjwlOrFBhBaEiwAw4bYDX7Is580Mx1gPodrIhVO8bDYCNxZA_2bpd-xm5dG6XsHDshkH98HhBoCNkMQAvD_BwE:G:s&s_kwcid=AL!7961!3!766892219266!b!!g!!senior%20citizen%20health%20insurance&gad_source=1&gad_campaignid=16722486885&gbraid=0AAAAADs9tFhPILSeKpFO4PdOjZThe3aKC&gclid=CjwKCAjwlOrFBhBaEiwAw4bYDX7Is580Mx1gPodrIhVO8bDYCNxZA_2bpd-xm5dG6XsHDshkH98HhBoCNkMQAvD_BwE/\n"
            "You can also visit https://www.policybazaar.com/ for comparisons."
        )
        
        dispatcher.utter_message(text=response)
        return []