# -----------------------
# CrimInsight Engine
# -----------------------

# Import tools we need
import streamlit as st              # For building the web app interface
import json                         # For reading JSON files (data storage)
import re                           # For searching text patterns
from collections import defaultdict # Special dictionary that auto-creates values
from transformers import pipeline   # Pre-trained AI models
import torch                        # Used to check if GPU is available

# -----------------------
# 1️⃣ Load Models (AI brains)
# -----------------------

# Cache = load once, reuse (faster app)
@st.cache_resource
def load_models():
    # Use GPU if available, otherwise CPU
    device = 0 if torch.cuda.is_available() else -1

    # This model classifies text into categories (without training)
    classifier = pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-1",
        device=device
    )

    # This model finds names of people, places, organizations
    ner_model = pipeline(
        "ner",
        model="dbmdz/bert-large-cased-finetuned-conll03-english",
        aggregation_strategy="simple",  # Combines split words into full names
        device=device
    )

    return classifier, ner_model

# Load models into memory
classifier, ner_model = load_models()

# -----------------------
# 2️⃣ Load Knowledge Base (your custom data)
# -----------------------

@st.cache_resource
def load_knowledge():
    # Load crime facts (keywords + tags)
    with open("knowledge/crime_facts.json", "r", encoding="utf-8") as f:
        crime_facts = json.load(f)

    # Load taxonomy (crime types list)
    with open("knowledge/crime_signal_taxonomy.json", "r", encoding="utf-8") as f:
        taxonomy = json.load(f)["crime_signals"]

    return crime_facts, taxonomy

CRIME_FACTS, TAXONOMY = load_knowledge()


# -----------------------
# 2️⃣a Load Criminology Theories  # This section is responsible for loading all criminology theory files
# -----------------------

@st.cache_resource  # This tells Streamlit: "Run this once and remember the result to make the app faster"
def load_criminology_theories():  # This function will load ALL criminology theory JSON files into one place

    import glob, os  # Import tools:
    # - glob helps us find files using patterns (like "*.json")
    # - os helps us work with file paths safely

    theories = {}  # Create an empty dictionary where we will store ALL theories
    # Think of this like a big container to organize everything

    # Find all JSON files in the "criminology" folder
    theory_files = glob.glob(os.path.join("criminology", "*.json"))
    # Explanation:
    # - os.path.join("criminology", "*.json") builds a path like "criminology/*.json"
    # - "*.json" means "all files that end with .json"
    # - glob.glob(...) returns a list of all matching file paths

    for file in theory_files:  # Loop through each file found in the folder
        # Example: criminology/choice_theories.json, criminology/social_conflict_theories.json

        with open(file, "r", encoding="utf-8") as f:  # Open the file in read mode ("r")
            # encoding="utf-8" ensures text loads correctly
            data = json.load(f)  # Convert the JSON file into a Python dictionary
            # Now we can work with it like normal data

            # Each file usually looks like:
            # {
            #   "choice_theories": [ {...}, {...} ]
            # }
            # So "key" = "choice_theories"
            # and "entries" = list of theory objects

            for key, entries in data.items():  # Loop through each top-level key in the JSON file

                # If this category (like "choice_theories") is NOT already in our main dictionary
                if key not in theories:
                    theories[key] = []  # Create an empty list for that category

                # Add (extend) all theory entries into the category list
                theories[key].extend(entries)
                # Important difference:
                # - extend() adds ALL items from the list
                # - append() would add the list itself (we don't want that)

    return theories  # Return the full dictionary containing ALL theories from ALL files


CRIMINOLOGY_THEORIES = load_criminology_theories()


# Run the function immediately and store the result in a global variable
# Now the rest of your app can use CRIMINOLOGY_THEORIES anytime

# -----------------------
# 3️⃣ Build Quick Lookup for Facts  # This section creates a fast way to find crime facts by their ID
# -----------------------

def build_fact_lookup(crime_facts):  # Define a function that takes in all crime facts data

    lookup = {}  # Create an empty dictionary
    # Think of this like a "super fast index" or a dictionary in a book
    # It will let us instantly find facts using their ID instead of searching slowly

    # Loop through all sections and their entries
    # Example:
    # crime_facts might look like:
    # {
    #   "violent_crime": [ {...}, {...} ],
    #   "property_crime": [ {...}, {...} ]
    # }
    for section, entries in crime_facts.items():  # Go through each section (like "violent_crime")

        for entry in entries:  # Go through each fact inside that section

            # Each entry has a unique ID like "assault_1" or "theft_2"
            # We use that ID as the key in our lookup dictionary
            lookup[entry["id"]] = {  # Store data under that ID

                "description": entry.get("description", ""),
                # Get the description of the fact
                # .get() is used instead of ["description"] to avoid crashes if missing
                # "" means default to empty text if not found

                "section": section
                # Store which section this fact belongs to (like "violent_crime")
            }

            # After this runs, lookup might look like:
            # {
            #   "assault_1": { "description": "...", "section": "violent_crime" },
            #   "theft_2": { "description": "...", "section": "property_crime" }
            # }

    return lookup  # Return the completed lookup dictionary


FACT_LOOKUP = build_fact_lookup(CRIME_FACTS)


# Call the function right away using your loaded data (CRIME_FACTS)
# Store the result in a global variable so the whole app can use it
# Now anytime you have an ID, you can instantly find its description and section

# -----------------------
# 4️⃣ Clean Text (important for matching)
# -----------------------

def clean_text(text):
    text = text.lower()  # convert to lowercase
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)  # remove special characters
    return text

# -----------------------
# 5️⃣ Keyword Intelligence  # This section is about spotting words that hint at crimes
# -----------------------

# Strong crime-related words  # These words are very serious and usually mean a big crime happened
HIGH_SIGNAL = {
    "murder", "homicide", "killing", "rape",  # Words about killing or sexual crimes
    "sexual assault", "molestation", "assaulted sexually",  # More sexual crime words
    "shooting", "shot", "gunfire", "opened fire",  # Words about gun violence
    "stabbing", "stabbed", "knife attack", "slashed",  # Words about knife attacks
    "kidnapping", "abduction", "trafficking", "human trafficking",  # Words about taking someone or illegal trade
    "armed robbery", "carjacking",  # Robbery with weapons or stealing cars
    "charged with murder", "suspected killer", "fatal attack",  # Legal terms related to serious crime
    "sexual abuse", "sexual act", "sexual conduct", "forcible touching",  # More sexual crime words
    "sex offender", "child abuse", "minor"  # Words involving children and offenders
}

# Medium strength signals  # These words might indicate crime, but less serious than HIGH_SIGNAL
MEDIUM_SIGNAL = {
    "assault", "attacked", "beaten", "hit", "punched", "injured",  # General violence
    "theft", "stolen", "burglary", "break-in", "broke into",  # Stealing property
    "robbery", "mugging", "looted",  # Theft with confrontation
    "fraud", "scam", "phishing", "identity theft", "hacked",  # Tricky crimes like cheating or hacking
    "threat", "threatened", "intimidation", "extortion", "blackmail",  # Threatening or scaring people
    "arson", "set fire", "burned", "vandalized", "damage",  # Fire or destroying property
    "fled", "escaped", "suspect", "investigation", "arrested"  # Words about people running or being caught
}

# Words we ignore (too generic)  # These words appear a lot but don’t tell us much about crime
LOW_SIGNAL_BLACKLIST = {
    "area", "location", "building", "person",  # Generic places or people
    "incident", "reported", "police", "authorities",  # General words about reporting or law enforcement
    "investigation", "case", "scene"  # Words that just describe events without details
}

# Assign importance score to keywords  # Function to give numbers to words so we know which are more serious
def get_weight(keyword):  # Define a function that checks a word and returns a score
    if keyword in HIGH_SIGNAL:  # If the word is very serious
        return 3.0  # Give it a high score
    elif keyword in MEDIUM_SIGNAL:  # If it’s medium importance
        return 2.0  # Give a medium score
    return 1.0  # Everything else gets the lowest score

# -----------------------
# 6️⃣ Detect if Article is Crime-Related  # This section decides if the article is about a crime
# -----------------------

def is_crime_article(text):  # Define a function that checks if the text talks about a crime
    text_clean = clean_text(text)  # First, make the text lowercase and remove weird symbols

    # Combine all keywords  # Put all HIGH and MEDIUM signal words together in one set
    all_keywords = HIGH_SIGNAL.union(MEDIUM_SIGNAL)

    # Count keyword matches  # Count how many crime words appear in the text
    keyword_matches = sum(
        1 for kw in all_keywords  # Go through each keyword
        if re.search(r"\b" + re.escape(kw) + r"\w*\b", text_clean)  # Check if it appears in the text (even with small variations)
    )

    # Legal system words (important!)  # Words that show someone went to court or got punished
    legal_indicators = [
        "charged", "indicted", "sentenced", "pleaded", "guilty",  # Legal actions and results
        "convicted", "prison", "jail", "court", "trial"  # Places or processes in the justice system
    ]

    # Count legal keyword matches  # See how many legal words are in the text
    legal_matches = sum(
        1 for kw in legal_indicators  # Go through each legal word
        if re.search(r"\b" + kw + r"\w*\b", text_clean)  # Check if it appears in the text
    )

    # If enough signals → it's a crime article  # If we see 2 or more crime/legal words, say “yes”
    return (keyword_matches + legal_matches) >= 2

# -----------------------
# 7️⃣ Entity Extraction (who, where, organizations)  # This section finds people, places, and organizations in the text
# -----------------------

def clean_entity(word):  # Function to clean a word detected as an entity
    word = word.replace("##", "").strip()  # Remove extra symbols (like ##) and whitespace
    if len(word) < 3:  # If the word is too short (like "a" or "of"), ignore it
        return None
    return word  # Return the cleaned word

def extract_entities(text):  # Function to find entities in the text
    entities = {"persons": [], "locations": [], "organizations": []}  # Start with empty lists for each type

    for ent in ner_model(text):  # Use the NER model to find entities in the text
        word = clean_entity(ent["word"])  # Clean the detected word
        if not word:  # Skip if the word was too short or invalid
            continue

        if ent["entity_group"] == "PER":  # If the model says it's a person
            entities["persons"].append(word)  # Add to the persons list
        elif ent["entity_group"] == "LOC":  # If the model says it's a location
            entities["locations"].append(word)  # Add to the locations list
        elif ent["entity_group"] == "ORG":  # If the model says it's an organization
            entities["organizations"].append(word)  # Add to the organizations list

    # Remove duplicates and sort alphabetically for neatness
    return {k: sorted(set(v)) for k, v in entities.items()}  # Return cleaned lists of entities

# -----------------------
# 8️⃣ Inference Engine (core intelligence)  # This section is the brain that figures out which crimes might be present in the text
# -----------------------

def run_inference_engine(text):  # Main function to analyze text for crime signals
    text_clean = clean_text(text)  # First, clean the text (lowercase, remove weird characters)

    detected = defaultdict(lambda: defaultdict(set))  # Stores detected keywords for each fact by section
    signal_scores = defaultdict(float)  # Stores scores for each crime signal tag

    # Loop through every section in our crime facts knowledge base
    for section, entries in CRIME_FACTS.items():
        for entry in entries:  # Loop through each fact in that section
            entry_id = entry.get("id")  # Get the unique ID of the fact
            keywords = entry.get("keywords", [])  # Get keywords linked to this fact
            tags = entry.get("tags", [])  # Get tags (like categories) for the fact

            for kw in keywords:  # Loop through each keyword
                kw_clean = kw.lower()  # Make lowercase for easy matching

                if kw_clean in LOW_SIGNAL_BLACKLIST:  # Skip generic words like "area" or "incident"
                    continue

                # Check if the keyword appears in the text
                if re.search(r"\b" + re.escape(kw_clean) + r"\b", text_clean):
                    weight = get_weight(kw_clean)  # Get the importance of this keyword

                    detected[section][entry_id].add(kw_clean)  # Store it in detected facts

                    for tag in tags:  # Add weight to each related tag
                        signal_scores[tag] += weight

    enriched_detected = {}  # Prepare a nicer version for output

    for section, entries in detected.items():  # Loop through detected sections
        enriched_detected[section] = []  # Start a list for each section

        for entry_id, kws in entries.items():  # Loop through each fact ID
            enriched_detected[section].append({  # Add detailed info for each fact
                "id": entry_id,  # Fact ID
                "description": FACT_LOOKUP.get(entry_id, {}).get("description", ""),  # Short description
                "evidence_keywords": sorted(list(kws)),  # Keywords found in text
                "signal_strength": round(sum(get_weight(k) for k in kws), 2)  # Total strength score of keywords
            })

    inferred_types = []  # List to store the types of crimes inferred
    if signal_scores:  # Only if we have some scores
        sorted_scores = sorted(signal_scores.items(), key=lambda x: x[1], reverse=True)  # Sort tags by score
        top_score = sorted_scores[0][1]  # Highest score

        for tag, score in sorted_scores:  # Loop through tags in order
            if score >= max(2.5, top_score * 0.6):  # Keep top signals above a threshold
                inferred_types.append(tag)  # Add it to inferred crime types
            if len(inferred_types) >= 3:  # Only take up to 3 types to keep it simple
                break

    # Return all the information in a structured way
    return {
        "detected_signals": enriched_detected,  # Keywords found per fact
        "signal_scores": dict(signal_scores),  # Scores for each crime tag
        "inferred_crime_types": inferred_types  # Top inferred crime types
    }

# -----------------------
# 8️⃣a Criminology Theory Analysis  # This section checks which criminology theories fit the article
# -----------------------

def build_explanation(theory_name, keywords):  # Function to make a simple explanation sentence
    # If there are no keywords found, just say it's based on general crime patterns
    if not keywords or keywords == ["contextual signals detected"]:
        return f"This article reflects {theory_name} based on contextual crime patterns and detected signals."
    # Otherwise, mention the specific keywords that triggered the theory
    return f"This article reflects {theory_name} due to the presence of: {', '.join(keywords)}."

def run_criminological_analysis(text, signal_scores=None):  # Main function to analyze criminology theories
    text_clean = clean_text(text)  # Clean the text first
    detected_theories = []  # This will store theories that match the text

    # Loop through all theory categories (like "choice_theories", "social_conflict_theories")
    for category, entries in CRIMINOLOGY_THEORIES.items():

        # Flatten nested lists safely if entries are in a dict
        if isinstance(entries, dict):
            all_entries = []  # Temporary list to store all theories
            for sublist in entries.values():
                if isinstance(sublist, list):
                    all_entries.extend(sublist)
        elif isinstance(entries, list):
            all_entries = entries  # Already a list, use it directly
        else:
            continue  # Skip anything else

        # Loop through every individual theory entry
        for entry in all_entries:
            if not isinstance(entry, dict):
                continue  # Skip if the entry is not a proper dictionary

            # Look for keywords in the text that match this theory
            matched_keywords = [
                kw for kw in entry.get("keywords", [])
                if re.search(r"\b" + re.escape(kw.lower()) + r"\w*\b", text_clean)
            ]

            signal_score = 0  # Will sum up relevant signal scores
            signal_evidence = []  # Keep track of which tags contributed

            # If we have signal scores from the inference engine, add them
            if signal_scores:
                for tag in entry.get("signal_mapping", []):
                    val = signal_scores.get(tag, 0)  # Get score for this tag
                    if val > 0:
                        signal_score += val  # Add it to the total
                        signal_evidence.append(tag)  # Record which tag triggered it

            # Skip this theory if nothing matched at all
            if len(matched_keywords) == 0 and signal_score == 0:
                continue

            weight = entry.get("weight", 1.0)  # Importance of keyword match
            threshold = entry.get("threshold", 1.5)  # Minimum score to consider theory relevant

            # If signals exist, relax the threshold a bit
            if signal_score > 0:
                threshold *= 0.7

            keyword_score = len(matched_keywords) * weight  # Score from keywords
            score = keyword_score + (signal_score * 0.7)  # Combine with signal score (weighted)

            combined_evidence = matched_keywords + signal_evidence  # All reasons we matched

            if not combined_evidence:  # If nothing at all, add a default note
                combined_evidence = ["contextual signals detected"]

            # If score passes the threshold, consider this theory detected
            if score >= threshold:
                detected_theories.append({
                    "theory": entry.get("name"),  # Name of the theory
                    "category": category,  # Category it belongs to
                    "score": round(score, 2),  # Rounded score for readability
                    "evidence": combined_evidence,  # Keywords and signals found
                    "explanation": build_explanation(entry.get("name"), combined_evidence),  # Easy-to-read explanation
                    "insight": entry.get("facts", [])[:3]  # Show first 3 facts for quick insight
                })

    # Return the top 3 theories sorted by score (highest first)
    return sorted(detected_theories, key=lambda x: x["score"], reverse=True)[:3]

# -----------------------
# 9️⃣ Format Output  # This section makes the results look nice and organized
# -----------------------

def enrich_taxonomy(crime_types, inference):  # Function to organize crime types with extra info
    # Return a dictionary with a structure that includes description, detected types, and scores
    return {
        "crime_type": {  # The main field is "crime_type"
            "description": TAXONOMY["crime_type"]["description"],  # Description of what this crime type is
            "detected": crime_types,  # The list of crime types we found in the article
            "evidence_scores": inference["signal_scores"]  # The scores that show how strong each signal was
        }
    }  # This dictionary can be directly shown in the UI or used elsewhere

# -----------------------
# 🔟 Main Analysis Function  # This is the main function that runs the full crime analysis
# -----------------------

def classify_crime(headline, article):  # Function takes the article headline and full text
    full_text = f"{headline}. {article}"  # Combine headline and article into one big text string

    # 🔹 Run the main inference engine to detect crime signals and scores
    inference = run_inference_engine(full_text)

    # 🔹 Get the list of possible crime labels from the taxonomy
    candidate_labels = TAXONOMY["crime_type"]["values"]

    # 🔹 Use the AI model to classify the article into possible crime categories
    zs_result = classifier(full_text, candidate_labels=candidate_labels, multi_label=True)

    # 🔹 Convert model output into a simple dictionary: {"crime_type": score}
    model_scores = dict(zip(zs_result["labels"], zs_result["scores"]))

    # 🔹 Keep only strong model predictions (score >= 0.5)
    filtered_model = {k: v for k, v in model_scores.items() if v >= 0.5}

    # 🔹 Combine AI model results with inference engine results
    combined = set(filtered_model.keys()) | set(inference["inferred_crime_types"])

    # 🔹 Compute final scores for each crime type by mixing model + signal scores
    final_scores = {}
    for tag in combined:
        final_scores[tag] = model_scores.get(tag, 0) + inference["signal_scores"].get(tag, 0) * 0.1

    # 🔹 Pick the top 3 crime types with the highest final score
    final_types = [t for t, _ in sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:3]]

    # 🔹 Extract named entities (people, places, organizations) from the article
    entities = extract_entities(full_text)

    # 🔹 Add enriched information (description + evidence scores) for detected crime types
    enriched_fields = enrich_taxonomy(final_types, inference)

    # 🔹 Run criminological theory analysis to provide insights on detected patterns
    criminology_results = run_criminological_analysis(
        full_text,
        signal_scores=inference["signal_scores"]
    )

    # 🔹 Return a structured dictionary with all the analysis results
    return {
        "crime_types": final_types,  # Top crime types detected
        "model_scores": {k: round(float(v), 3) for k, v in model_scores.items()},  # AI model scores rounded
        "entities": entities,  # Detected people, places, organizations
        "inference": {  # Inference engine results with enriched fields
            **inference,
            "inferred_fields": enriched_fields
        },
        "criminological_theories": criminology_results  # Top criminology theory insights
    }

# -----------------------
# 1️⃣1️⃣ UI (what the user sees)  # This section controls what the user sees in the web app
# -----------------------

# 🔹 Set the title of the browser tab and make the layout wide
st.set_page_config(page_title="CrimInsight Engine", layout="wide")

# 🔹 Show a big title at the top of the page
st.title("🚔 CrimInsight Engine")

# 🔹 Show a small description under the title
st.write("Fusion AI: Weighted Intelligence + Explainable Evidence + Inference Engine")
st.write("This app uses AI to analyze and apply various criminological theories to crime-related news articles.")
st.write("Simply copy-paste both the article's headline and body text into the appropriate fields and the press \"Analyze\".")

# 🔹 Create a text box for the user to enter the article headline
headline = st.text_input("📰 Headline")

# 🔹 Create a bigger text area for the full article body, with height 250px
article = st.text_area("📄 Article Body", height=250)

# 🔹 Create a button that says "Analyze" which the user can click
if st.button("Analyze"):

    # 🔹 Check if headline or article is empty after removing extra spaces
    if not headline.strip() or not article.strip():
        st.warning("Please enter both headline and article.")  # Show warning if empty

    else:  # If both headline and article exist
        full_text = headline + ". " + article  # Combine them into one text

        # 🔹 First check if this seems like a crime-related article
        if not is_crime_article(full_text):
            st.error("This does not appear to be a crime-related article.")  # Show error if not

        else:  # If it is a crime article
            # 🔹 Show a spinner animation while the AI runs
            with st.spinner("Running full intelligence analysis..."):
                result = classify_crime(headline, article)  # Run the main analysis function

            # 🔹 Show the detected crime types in JSON format
            st.subheader("📊 Crime Types")
            st.json(result["inference"]["inferred_fields"])

            # 🔹 Show the AI model scores as a bar chart
            st.subheader("📈 Model Scores")
            st.bar_chart(result["model_scores"])

            # 🔹 Show the evidence-based inference engine output
            st.subheader("🧠 Inference Engine (Evidence-Based)")
            st.json(result["inference"])

            # 🔹 Show detected named entities (people, places, organizations)
            st.subheader("🧩 Entities")
            st.json(result["entities"])

            # 🔹 Show the criminological insights section
            st.subheader("🧠 Criminological Insights")

            # 🔹 Get the theories detected by the analysis
            theories = result["criminological_theories"]

            # 🔹 If no strong theories were found, show an info message
            if not theories:
                st.info("No strong criminological theory detected.")

            else:  # If theories were found
                for t in theories:  # Loop through each detected theory
                    # 🔹 Show the theory name and its category
                    st.markdown(f"### 📌 {t['theory']} ({t['category']})")

                    # 🔹 Explain why this theory applies
                    st.markdown(f"**Why it applies:** {t['explanation']}")

                    # 🔹 Show the key signals detected in the article
                    st.markdown(f"**Key signals detected:** {', '.join(t['evidence'])}")

                    # 🔹 Show the short criminological insights/facts
                    st.markdown("**Criminological insight:**")
                    for fact in t["insight"]:  # Loop through each fact
                        st.markdown(f"- {fact}")  # Show as a bullet point

                    # 🔹 Add a horizontal line to separate each theory
                    st.markdown("---")