"""Decoupled knowledge base. Owner: Member 6.

Keys MUST match settings.CLASS_NAMES. Entries are compiled from reputable
agronomy sources (IRRI Rice Knowledge Bank, university extension services).

Disclaimer: This application is an educational and decision-support aid only,
and is not a substitute for professional diagnosis by a certified agronomist
or local agricultural extension officer.
"""
from __future__ import annotations

from typing import Dict, List, TypedDict


DISCLAIMER: str = (
    "Disclaimer: RiceGuard AI provides educational information only and is not a "
    "substitute for professional field diagnosis by a certified agronomist or local "
    "agricultural extension service."
)


class DiseaseInfo(TypedDict):
    description: str
    symptoms: List[str]
    causes: List[str]
    management: List[str]
    sources: List[str]


DISEASE_INFO: Dict[str, DiseaseInfo] = {
    "Healthy Rice Leaf": {
        "description": (
            "A healthy rice leaf exhibits uniform green coloration, intact leaf blades, "
            "and normal photosynthetic vigor without necrotic lesions, water-soaked streaks, "
            "or fungal sporulation. " + DISCLAIMER
        ),
        "symptoms": [
            "Uniform light-to-dark green leaf blade color depending on growth stage and cultivar",
            "Smooth, intact leaf margins and tips without yellowing, browning, or wilting",
            "Absence of spots, lesions, fungal fuzz, or bacterial ooze",
        ],
        "causes": [
            "Balanced macro- and micronutrient supply (nitrogen, phosphorus, potassium, silicon)",
            "Proper water management, adequate sunlight, and effective pest and weed control",
        ],
        "management": [
            "Continue routine weekly field scouting to detect early signs of pests or disease",
            "Apply balanced nitrogen fertilizer in split doses based on Leaf Color Chart (LCC) readings",
            "Maintain proper plant spacing for airflow and avoid prolonged stagnant water stress",
            "Use certified disease-free seeds for subsequent planting cycles",
        ],
        "sources": [
            "IRRI Rice Knowledge Bank - Crop Health & Nutrient Management: http://www.knowledgebank.irri.org/",
            "FAO Integrated Pest Management (IPM) in Rice Production",
        ],
    },
    "Bacterial Leaf Blight": {
        "description": (
            "Bacterial Leaf Blight (BLB), caused by Xanthomonas oryzae pv. oryzae, is a "
            "destructive vascular bacterial disease of irrigated and rainfed lowland rice. "
            "It causes wilting of seedlings (kresek) and yellowing and drying of leaves, "
            "significantly reducing grain filling and yield. " + DISCLAIMER
        ),
        "symptoms": [
            "Water-soaked yellow-orange stripes starting at leaf tips and margins that spread downward",
            "Wavy, irregular yellow-to-white lesions along leaf edges that eventually turn grayish-white as fungi colonize dead tissue",
            "Milky or opaque bacterial ooze droplets visible on young lesions early in the morning",
            "Severe seedling wilting and death ('kresek' phase) 1–3 weeks after transplanting",
        ],
        "causes": [
            "Bacterium Xanthomonas oryzae pv. oryzae entering through hydathodes or leaf wounds",
            "Warm temperatures (25–34°C), high humidity, heavy rainfall, and strong winds that wound leaves",
            "Excessive nitrogen fertilizer application and deep, stagnant irrigation water",
            "Spread via infected seeds, crop stubble, weeds, and splashing irrigation water",
        ],
        "management": [
            "Plant resistant rice varieties carrying Xa resistance genes recommended for your region",
            "Use balanced fertilization and avoid excessive nitrogen applications",
            "Ensure good field drainage and avoid flooding nurseries or fields during severe outbreaks",
            "Keep fields clean by removing weed hosts and plowing under infected rice stubble after harvest",
            "Allow fallow fields to dry thoroughly between cropping seasons to reduce bacterial survival",
        ],
        "sources": [
            "IRRI Rice Knowledge Bank - Bacterial Blight: http://www.knowledgebank.irri.org/training/fact-sheets/pest-management/diseases/item/bacterial-blight",
            "UC IPM Pest Management Guidelines: Rice - Bacterial Leaf Blight",
        ],
    },
    "Brown Spot": {
        "description": (
            "Brown Spot, caused by the fungus Bipolaris oryzae (Cochliobolus miyabeanus), is a "
            "chronic fungal disease affecting rice leaves, leaf sheaths, and glumes. It is commonly "
            "associated with nutrient-deficient or moisture-stressed soils and lowers both grain "
            "yield and milling quality. " + DISCLAIMER
        ),
        "symptoms": [
            "Numerous small, circular to oval dark-brown or reddish-brown lesions scattered across the leaf blade",
            "Older lesions develop a gray or whitish center surrounded by a dark-brown margin and yellow halo",
            "Lesions can coalesce in severe infections, causing entire leaves to wither and dry prematurely",
            "Dark brown or black discoloration on glumes and grain kernels ('pecky rice')",
        ],
        "causes": [
            "Fungus Bipolaris oryzae transmitted through infected seeds, soil, and crop debris",
            "Soils deficient in potassium, silicon, or nitrogen, or poorly drained/stressed soils",
            "High relative humidity (>86%) combined with temperatures between 25°C and 30°C",
            "Continuous drought stress or intermittent dry spells in rainfed fields",
        ],
        "management": [
            "Improve soil fertility by correcting potassium, silicon, and balanced nitrogen deficiencies",
            "Use certified, disease-free seeds and apply hot-water seed treatment (53–54°C for 10–12 minutes) or approved fungicidal seed dressings",
            "Plant locally adapted varieties with tolerance to Brown Spot",
            "Maintain consistent water levels to prevent drought stress during vegetative and reproductive stages",
            "Remove infected crop residues and volunteer rice plants after harvest",
        ],
        "sources": [
            "IRRI Rice Knowledge Bank - Brown Spot: http://www.knowledgebank.irri.org/training/fact-sheets/pest-management/diseases/item/brown-spot",
            "LSU AgCenter Rice Disease Management Guide - Brown Spot",
        ],
    },
    "Rice Blast": {
        "description": (
            "Rice Blast, caused by the fungus Magnaporthe oryzae (Pyricularia oryzae), is one of "
            "the most damaging diseases of rice worldwide. It can infect all above-ground parts of "
            "the plant—leaves, collars, nodes, and panicle necks—causing severe yield losses when "
            "neck blast occurs. " + DISCLAIMER
        ),
        "symptoms": [
            "Diamond- or spindle-shaped lesions with gray-white centers and dark-brown or reddish-brown borders on leaves",
            "Lesions enlarge and merge, killing entire leaves ('leaf blast') and giving fields a scorched appearance",
            "Brown-to-black lesions at the leaf collar ('collar rot') causing the leaf blade to droop or break off",
            "Blackish lesions at the panicle base ('neck blast') resulting in blanked white panicles or broken stems",
        ],
        "causes": [
            "Fungus Magnaporthe oryzae dispersed rapidly via airborne spores (conidia)",
            "Prolonged leaf wetness from heavy dew, frequent drizzle, or overcast skies",
            "Cool to moderate temperatures (20–28°C) and high relative humidity (>90%)",
            "High nitrogen fertilizer rates, dense planting, and aerobic/drought-stressed soil conditions",
        ],
        "management": [
            "Grow blast-resistant cultivars and rotate varieties with different resistance genes",
            "Split nitrogen fertilizer applications rather than applying a single heavy dose",
            "Maintain continuous shallow flooding where possible, as water stress increases blast susceptibility",
            "Avoid overly dense seeding or transplanting to improve canopy ventilation and reduce leaf wetness",
            "Apply targeted systemic fungicides only when disease thresholds are reached at susceptible stages (booting/heading), following local extension guidance",
        ],
        "sources": [
            "IRRI Rice Knowledge Bank - Blast (Leaf and Collar): http://www.knowledgebank.irri.org/training/fact-sheets/pest-management/diseases/item/blast-leaf-collar",
            "University of Arkansas Cooperative Extension - Rice Blast Management",
        ],
    },
}

_FALLBACK: DiseaseInfo = {
    "description": (
        "No verified agronomy information is available for this class yet. " + DISCLAIMER
    ),
    "symptoms": [],
    "causes": [],
    "management": [],
    "sources": [
        "IRRI Rice Knowledge Bank: http://www.knowledgebank.irri.org/",
    ],
}


def get_disease_info(class_name: str) -> DiseaseInfo:
    """Return structured disease metadata for `class_name` without raising exceptions."""
    if not isinstance(class_name, str):
        return _FALLBACK
    cleaned = class_name.strip()
    return DISEASE_INFO.get(cleaned, _FALLBACK)