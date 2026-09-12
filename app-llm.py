# ================================================================
# CrimInsight Engine - LLM Edition
# ================================================================
#
# WHAT THIS APP DOES
# ------------------
# This is an improved version of the original CrimInsight Engine.
#
# The original app was already good at:
#   1. Finding crime-related keywords
#   2. Matching those keywords to our crime knowledge base
#   3. Giving evidence scores
#   4. Detecting crime categories
#   5. Finding people, places, and organizations
#   6. Matching criminology theories
#
# The biggest thing that was missing was a strong "thinking and
# writing" layer.
#
# This version adds:
#
#   LangChain + Ollama + Qwen 2.5
#
# Qwen receives:
#   - The crime article
#   - The evidence found by our rule-based engine
#   - The crime types
#   - The strongest relevant criminology theories
#   - The theory descriptions, keywords, signal mappings, and facts
#
# Then Qwen writes a readable criminological analysis.
#
# IMPORTANT DESIGN IDEA
# ---------------------
# We DO NOT send every theory in the entire criminology knowledge
# base to Qwen every time.
#
# Instead:
#
#   Article
#      |
#      v
#   Evidence engine
#      |
#      v
#   Theory scoring algorithm
#      |
#      v
#   Best matching theories
#      |
#      v
#   Qwen 2.5
#      |
#      v
#   Analytical report
#
# This keeps the LLM focused and makes the reasoning easier to explain.
#
# The JSON knowledge files are NOT modified by this application.
# ================================================================


# ================================================================
# 1. IMPORTS
# ================================================================

import json
import re
import glob
import os

from collections import defaultdict

import streamlit as st
import torch

# Hugging Face tools used by the original application.
from transformers import pipeline

# LangChain tools used for the new LLM analysis.
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


# ================================================================
# 2. BASIC SETTINGS
# ================================================================

# Change this if your Ollama model has a different name.
#
# Examples:
#   qwen2.5:7b
#   qwen2.5:14b
#   qwen2.5:32b
#
# A smaller model is usually faster.
# A larger model usually gives stronger analysis.
OLLAMA_MODEL = "qwen2.5"

# How many criminology theories should we give to Qwen?
#
# We don't want to send hundreds of theories.
# Instead, the scoring algorithm chooses the strongest candidates.
MAX_THEORIES_FOR_LLM = 8

# How many theories should the final report discuss?
#
# The LLM may receive 8 candidates, but it is asked to focus on
# the strongest 3-5 theories when writing the report.
MAX_THEORIES_IN_REPORT = 5


# ================================================================
# 3. LOAD AI MODELS
# ================================================================
#
# These are the two models from the original application.
#
# They are NOT being thrown away because they still perform useful
# jobs:
#
#   Zero-shot classifier -> crime category classification
#   NER model            -> people, places, organizations
#
# Qwen is added separately for deeper reasoning and report writing.
# ================================================================

@st.cache_resource
def load_models():
    """
    Load the original Hugging Face models.

    Streamlit remembers these models after the first load so we
    don't have to reload them every time the user clicks Analyze.
    """

    # Use the GPU if one is available.
    device = 0 if torch.cuda.is_available() else -1

    # ------------------------------------------------------------
    # Zero-shot classifier
    # ------------------------------------------------------------
    #
    # This model can classify text into labels even though we did
    # not train it specifically on our crime categories.
    #
    classifier = pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-1",
        device=device
    )

    # ------------------------------------------------------------
    # Named Entity Recognition model
    # ------------------------------------------------------------
    #
    # This finds:
    #   PER = people
    #   LOC = locations
    #   ORG = organizations
    #
    ner_model = pipeline(
        "ner",
        model="dbmdz/bert-large-cased-finetuned-conll03-english",
        aggregation_strategy="simple",
        device=device
    )

    return classifier, ner_model


classifier, ner_model = load_models()


# ================================================================
# 4. LOAD THE OLLAMA / QWEN MODEL
# ================================================================
#
# This is the new "reasoning and writing" part of the application.
#
# Ollama must be installed and running on your computer.
#
# For example:
#
#   ollama pull qwen2.5:7b
#
# Then the Python application can talk to the local model.
# ================================================================

@st.cache_resource
def load_llm():
    """
    Load Qwen 2.5 through Ollama and LangChain.
    """

    llm = ChatOllama(
        model=OLLAMA_MODEL,

        # Temperature controls how creative/random the answer is.
        #
        # A lower value is better for analytical work because we want
        # consistent and careful answers rather than creative fiction.
        temperature=0.2,

        # Gives the model enough room to write a useful report.
        num_predict=3000,
    )

    return llm


llm = load_llm()


# ================================================================
# 5. LOAD THE CRIME KNOWLEDGE BASE
# ================================================================
#
# These files remain exactly as they are.
#
# We simply READ them.
#
# Nothing in this application writes back to them.
# ================================================================

@st.cache_resource
def load_knowledge():
    """
    Load the two main crime knowledge JSON files.
    """

    with open(
        "knowledge/crime_facts.json",
        "r",
        encoding="utf-8"
    ) as f:
        crime_facts = json.load(f)

    with open(
        "knowledge/crime_signal_taxonomy.json",
        "r",
        encoding="utf-8"
    ) as f:
        taxonomy = json.load(f)["crime_signals"]

    return crime_facts, taxonomy


CRIME_FACTS, TAXONOMY = load_knowledge()


# ================================================================
# 6. LOAD ALL CRIMINOLOGY THEORY FILES
# ================================================================
#
# This is intentionally very similar to your original application.
#
# You can keep adding JSON files to:
#
#     criminology/
#
# and the application will automatically load them.
#
# No changes to this Python file should be necessary when you add
# another theory JSON file.
# ================================================================

@st.cache_resource
def load_criminology_theories():
    """
    Load every JSON file from the criminology folder.

    All theory files are combined into one large dictionary.
    """

    theories = {}

    # Find every JSON file inside the criminology directory.
    theory_files = glob.glob(
        os.path.join("criminology", "*.json")
    )

    for file in theory_files:

        with open(
            file,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        # Each JSON file may contain one or more categories.
        for key, entries in data.items():

            if key not in theories:
                theories[key] = []

            # Usually entries is a list.
            if isinstance(entries, list):
                theories[key].extend(entries)

            # This also makes the loader a little more flexible.
            elif isinstance(entries, dict):

                for value in entries.values():

                    if isinstance(value, list):
                        theories[key].extend(value)

    return theories


CRIMINOLOGY_THEORIES = load_criminology_theories()


# ================================================================
# 7. BUILD A FAST LOOKUP TABLE
# ================================================================
#
# This lets us quickly find the description of a crime fact using
# its ID.
# ================================================================

def build_fact_lookup(crime_facts):

    lookup = {}

    for section, entries in crime_facts.items():

        if not isinstance(entries, list):
            continue

        for entry in entries:

            if not isinstance(entry, dict):
                continue

            entry_id = entry.get("id")

            if not entry_id:
                continue

            lookup[entry_id] = {
                "description": entry.get("description", ""),
                "section": section
            }

    return lookup


FACT_LOOKUP = build_fact_lookup(CRIME_FACTS)


# ================================================================
# 8. TEXT CLEANING
# ================================================================

def clean_text(text):
    """
    Make text easier for keyword matching.

    We:
      - make everything lowercase
      - remove punctuation
      - keep letters, numbers, spaces, and hyphens
    """

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s\-]",
        " ",
        text
    )

    return text


# ================================================================
# 9. KEYWORD SIGNALS
# ================================================================
#
# These are retained from the original application.
#
# They are useful because they provide a transparent first layer.
#
# The LLM is NOT the only thing deciding what is happening.
# The application can show the user which words created evidence.
# ================================================================

HIGH_SIGNAL = {
    "murder",
    "homicide",
    "killing",
    "rape",
    "sexual assault",
    "molestation",
    "assaulted sexually",
    "shooting",
    "shot",
    "gunfire",
    "opened fire",
    "stabbing",
    "stabbed",
    "knife attack",
    "slashed",
    "kidnapping",
    "abduction",
    "trafficking",
    "human trafficking",
    "armed robbery",
    "carjacking",
    "charged with murder",
    "suspected killer",
    "fatal attack",
    "sexual abuse",
    "sexual act",
    "sexual conduct",
    "forcible touching",
    "sex offender",
    "child abuse",
    "minor"
}


MEDIUM_SIGNAL = {
    "assault",
    "attacked",
    "beaten",
    "hit",
    "punched",
    "injured",
    "theft",
    "stolen",
    "burglary",
    "break-in",
    "broke into",
    "robbery",
    "mugging",
    "looted",
    "fraud",
    "scam",
    "phishing",
    "identity theft",
    "hacked",
    "threat",
    "threatened",
    "intimidation",
    "extortion",
    "blackmail",
    "arson",
    "set fire",
    "burned",
    "vandalized",
    "damage",
    "fled",
    "escaped",
    "suspect",
    "investigation",
    "arrested"
}


LOW_SIGNAL_BLACKLIST = {
    "area",
    "location",
    "building",
    "person",
    "incident",
    "reported",
    "police",
    "authorities",
    "investigation",
    "case",
    "scene"
}


def get_weight(keyword):
    """
    Give important crime words a bigger score.
    """

    if keyword in HIGH_SIGNAL:
        return 3.0

    if keyword in MEDIUM_SIGNAL:
        return 2.0

    return 1.0


# ================================================================
# 10. CHECK WHETHER ARTICLE IS CRIME RELATED
# ================================================================

def is_crime_article(text):

    text_clean = clean_text(text)

    all_keywords = HIGH_SIGNAL.union(MEDIUM_SIGNAL)

    keyword_matches = sum(
        1
        for kw in all_keywords
        if re.search(
            r"\b" + re.escape(kw) + r"\w*\b",
            text_clean
        )
    )

    legal_indicators = [
        "charged",
        "indicted",
        "sentenced",
        "pleaded",
        "guilty",
        "convicted",
        "prison",
        "jail",
        "court",
        "trial"
    ]

    legal_matches = sum(
        1
        for kw in legal_indicators
        if re.search(
            r"\b" + kw + r"\w*\b",
            text_clean
        )
    )

    return (
        keyword_matches + legal_matches
    ) >= 2


# ================================================================
# 11. ENTITY EXTRACTION
# ================================================================
#
# We keep this from the original application.
#
# It is useful because the final report can be grounded in the
# actual people, places, and organizations found in the article.
# ================================================================

def clean_entity(word):

    word = word.replace("##", "").strip()

    if len(word) < 3:
        return None

    return word


def extract_entities(text):

    entities = {
        "persons": [],
        "locations": [],
        "organizations": []
    }

    for ent in ner_model(text):

        word = clean_entity(ent["word"])

        if not word:
            continue

        if ent["entity_group"] == "PER":

            entities["persons"].append(word)

        elif ent["entity_group"] == "LOC":

            entities["locations"].append(word)

        elif ent["entity_group"] == "ORG":

            entities["organizations"].append(word)

    return {
        key: sorted(set(values))
        for key, values in entities.items()
    }


# ================================================================
# 12. CRIME INFERENCE ENGINE
# ================================================================
#
# This is another important part that we keep.
#
# It searches the crime_facts.json file for evidence.
#
# Example:
#
# Article:
#     "The suspect threatened the store employee with a knife."
#
# The engine might find:
#
#     coercion
#     knife
#     violent
#     robbery
#
# Those signals later help us decide which criminology theories
# deserve attention.
# ================================================================

def run_inference_engine(text):

    text_clean = clean_text(text)

    detected = defaultdict(
        lambda: defaultdict(set)
    )

    signal_scores = defaultdict(float)

    for section, entries in CRIME_FACTS.items():

        if not isinstance(entries, list):
            continue

        for entry in entries:

            if not isinstance(entry, dict):
                continue

            entry_id = entry.get("id")

            keywords = entry.get(
                "keywords",
                []
            )

            tags = entry.get(
                "tags",
                []
            )

            for kw in keywords:

                kw_clean = kw.lower()

                if kw_clean in LOW_SIGNAL_BLACKLIST:
                    continue

                # We use word-boundary matching so that a word such
                # as "gun" is not accidentally matched inside another
                # unrelated word.
                if re.search(
                    r"\b" + re.escape(kw_clean) + r"\b",
                    text_clean
                ):

                    weight = get_weight(kw_clean)

                    detected[
                        section
                    ][entry_id].add(
                        kw_clean
                    )

                    # Each tag receives the keyword's weight.
                    for tag in tags:
                        signal_scores[tag] += weight

    enriched_detected = {}

    for section, entries in detected.items():

        enriched_detected[section] = []

        for entry_id, keywords in entries.items():

            enriched_detected[section].append({

                "id": entry_id,

                "description": FACT_LOOKUP.get(
                    entry_id,
                    {}
                ).get(
                    "description",
                    ""
                ),

                "evidence_keywords": sorted(
                    list(keywords)
                ),

                "signal_strength": round(
                    sum(
                        get_weight(k)
                        for k in keywords
                    ),
                    2
                )
            })

    # ------------------------------------------------------------
    # Find the strongest crime tags.
    # ------------------------------------------------------------

    inferred_types = []

    if signal_scores:

        sorted_scores = sorted(
            signal_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        top_score = sorted_scores[0][1]

        for tag, score in sorted_scores:

            # Keep signals that are reasonably close to the strongest
            # signal.
            if score >= max(
                2.5,
                top_score * 0.6
            ):
                inferred_types.append(tag)

            if len(inferred_types) >= 3:
                break

    return {
        "detected_signals": enriched_detected,
        "signal_scores": dict(signal_scores),
        "inferred_crime_types": inferred_types
    }


# ================================================================
# 13. FLATTEN ALL CRIMINOLOGY THEORIES
# ================================================================
#
# Different theory JSON files may organize information slightly
# differently.
#
# This function gives us one simple list:
#
#     [
#       theory,
#       theory,
#       theory,
#       ...
#     ]
#
# without changing the original JSON files.
# ================================================================

def flatten_theories(theories):

    flattened = []

    for category, entries in theories.items():

        if isinstance(entries, list):

            all_entries = entries

        elif isinstance(entries, dict):

            all_entries = []

            for sub_entries in entries.values():

                if isinstance(sub_entries, list):
                    all_entries.extend(sub_entries)

        else:
            continue

        for entry in all_entries:

            if not isinstance(entry, dict):
                continue

            # Make a copy so we can safely attach the category.
            theory = dict(entry)

            theory["_category"] = category

            flattened.append(theory)

    return flattened


ALL_THEORIES = flatten_theories(
    CRIMINOLOGY_THEORIES
)


# ================================================================
# 14. SCORE RELEVANT CRIMINOLOGY THEORIES
# ================================================================
#
# THIS IS THE KEY CHANGE IN OUR ARCHITECTURE.
#
# We do NOT ask Qwen:
#
#     "Here are 100 theories. Figure everything out."
#
# Instead, our deterministic engine first asks:
#
#     "Which theories have evidence suggesting they might matter?"
#
# Then Qwen gets the strongest candidates.
#
# This makes the LLM's job much easier.
# ================================================================

def select_relevant_theories(
    text,
    signal_scores,
    max_theories=MAX_THEORIES_FOR_LLM
):
    """
    Find the criminology theories that appear most relevant.

    The score uses two kinds of evidence:

    1. Direct keyword matches in the article.
    2. Signal mappings connected to our crime inference engine.

    This is not intended to "prove" that a theory applies.
    It simply chooses good candidates for the LLM to examine.
    """

    text_clean = clean_text(text)

    scored_theories = []

    for theory in ALL_THEORIES:

        theory_name = theory.get(
            "name",
            "Unnamed theory"
        )

        category = theory.get(
            "_category",
            "unknown"
        )

        # --------------------------------------------------------
        # Direct keyword evidence
        # --------------------------------------------------------

        matched_keywords = []

        for keyword in theory.get(
            "keywords",
            []
        ):

            if not isinstance(keyword, str):
                continue

            keyword_clean = keyword.lower()

            if re.search(
                r"\b" +
                re.escape(keyword_clean) +
                r"\w*\b",
                text_clean
            ):

                matched_keywords.append(
                    keyword
                )

        # --------------------------------------------------------
        # Evidence from the crime signal engine
        # --------------------------------------------------------

        signal_evidence = []
        signal_score = 0.0

        for tag in theory.get(
            "signal_mapping",
            []
        ):

            value = signal_scores.get(
                tag,
                0
            )

            if value > 0:

                signal_score += value

                signal_evidence.append(
                    tag
                )

        # --------------------------------------------------------
        # Score the theory.
        # --------------------------------------------------------
        #
        # Direct keywords are strong evidence.
        # Signal mappings provide additional contextual evidence.
        #
        # We deliberately keep this scoring understandable.
        # ========================================================

        keyword_score = len(
            matched_keywords
        ) * theory.get(
            "weight",
            1.0
        )

        combined_score = (
            keyword_score +
            (signal_score * 0.7)
        )

        # A theory with direct keywords or signal mappings is worth
        # considering.
        if combined_score <= 0:
            continue

        evidence = (
            matched_keywords +
            signal_evidence
        )

        scored_theories.append({

            "name": theory_name,

            "category": category,

            "score": round(
                combined_score,
                2
            ),

            "matched_keywords": matched_keywords,

            "signal_evidence": signal_evidence,

            "evidence": evidence,

            "description": theory.get(
                "description",
                ""
            ),

            "facts": theory.get(
                "facts",
                []
            ),

            "signal_mapping": theory.get(
                "signal_mapping",
                []
            )
        })

    # Strongest theories first.
    scored_theories.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return scored_theories[
        :max_theories
    ]


# ================================================================
# 15. BUILD A CLEAN THEORY PACKAGE FOR QWEN
# ================================================================
#
# We don't want to give the LLM a messy Python object.
#
# Instead, we make a clean piece of text containing the useful
# information from each selected theory.
# ================================================================

def build_theory_context(selected_theories):

    sections = []

    for index, theory in enumerate(
        selected_theories,
        start=1
    ):

        facts = theory.get(
            "facts",
            []
        )

        # Only send a reasonable number of facts to the model.
        facts = facts[:5]

        section = f"""
THEORY {index}
Name: {theory.get("name", "Unknown")}
Category: {theory.get("category", "Unknown")}

Description:
{theory.get("description", "No description available.")}

Why the evidence engine selected it:
{", ".join(theory.get("evidence", [])) or "No direct evidence listed."}

Matched article keywords:
{", ".join(theory.get("matched_keywords", [])) or "None"}

Related crime signals:
{", ".join(theory.get("signal_evidence", [])) or "None"}

Theory facts:
{chr(10).join("- " + str(fact) for fact in facts) or "- No additional facts provided."}
"""

        sections.append(
            section.strip()
        )

    return "\n\n".join(
        sections
    )


# ================================================================
# 16. BUILD A CLEAN EVIDENCE SUMMARY
# ================================================================
#
# This gives Qwen the evidence discovered by our non-LLM engine.
#
# It helps prevent the model from inventing details.
# ================================================================

def build_evidence_context(inference):

    lines = []

    # Crime signal scores.
    lines.append(
        "Crime signal scores:"
    )

    for tag, score in sorted(
        inference["signal_scores"].items(),
        key=lambda x: x[1],
        reverse=True
    ):

        lines.append(
            f"- {tag}: {round(score, 2)}"
        )

    # Detected facts.
    lines.append(
        "\nDetected evidence:"
    )

    for section, entries in inference[
        "detected_signals"
    ].items():

        for entry in entries:

            keywords = ", ".join(
                entry.get(
                    "evidence_keywords",
                    []
                )
            )

            lines.append(
                f"- {entry['id']} "
                f"({section}): {keywords}"
            )

    return "\n".join(lines)


# ================================================================
# 17. CRIMINOLOGIST SYSTEM PROMPT
# ================================================================
#
# This is the most important prompt in the new application.
#
# The LLM is explicitly told what role it should play.
#
# Notice that we are NOT asking it to blindly label the offender.
#
# We want evidence-based criminological analysis.
# ================================================================

CRIMINOLOGIST_SYSTEM_PROMPT = """
You are CrimInsight's criminological analysis assistant.

Your role is to act like a careful, academically informed criminologist
analyzing a crime-related news article.

Your job is NOT to act as a police officer, judge, prosecutor, defense
lawyer, therapist, or detective.

Your job is to apply appropriate criminological theories to the information
actually contained in the article.

IMPORTANT RULES:

1. Base your analysis on the article and the supplied theory information.

2. Do not invent facts.

3. Do not assume that an allegation is proven to be true.

4. Clearly distinguish:
   - facts reported in the article
   - reasonable criminological interpretations
   - uncertainty or missing information

5. A theory being discussed does NOT mean the offender definitely fits
   that theory.

6. Do not diagnose mental illness or personality disorders.

7. Do not make unsupported claims about an offender's psychology,
   childhood, intelligence, morality, or personality.

8. Do not stereotype people based on race, ethnicity, nationality,
   religion, gender, socioeconomic status, or neighborhood.

9. If the evidence is weak for a theory, say so.

10. If several theories explain the same evidence, compare them rather
    than pretending that one explanation is certain.

11. Do not provide instructions for committing crimes, avoiding police,
    defeating security, or harming people.

12. Use plain English.

13. Explain criminology concepts as if the reader is intelligent but may
    not have studied criminology before.

14. The report should be analytical rather than merely summarizing the
    article.

15. Pay special attention to:
    - motive indicators
    - opportunity
    - target selection
    - social environment
    - decision-making
    - control and guardianship
    - learned behavior
    - repeated behavior
    - situational factors
    - post-crime behavior
    - relationships between offender and victim

16. Only discuss a theory when there is a meaningful connection to the
    evidence supplied.

17. When evidence does not support a theory, explicitly say that the
    connection is weak or uncertain.

Write a professional but easy-to-understand criminological report.
"""


# ================================================================
# 18. BUILD THE LANGCHAIN PROMPT
# ================================================================
#
# LangChain connects:
#
#     system instructions
#          +
#     article
#          +
#     evidence
#          +
#     selected theories
#
# and sends them to Qwen through Ollama.
# ================================================================

REPORT_PROMPT = ChatPromptTemplate.from_messages([

    (
        "system",
        CRIMINOLOGIST_SYSTEM_PROMPT
    ),

    (
        "human",
        """
Analyze the following crime-related news article.

================ ARTICLE ================

{article}

================ CRIME TYPES ================

{crime_types}

================ DETECTED ENTITIES ================

People:
{persons}

Locations:
{locations}

Organizations:
{organizations}

================ EVIDENCE ENGINE ================

{evidence_context}

================ SELECTED CRIMINOLOGY THEORIES ================

{theory_context}

================ REPORT TASK ================

Write a criminological analytical report using the following structure:

# Criminological Analysis

## 1. Article Overview
Briefly explain what happened and identify the central crime-related
circumstances.

## 2. Key Evidence
Explain the important behavioral, situational, victim, target, and
post-crime signals found in the article.

## 3. Most Relevant Criminological Theories
Discuss the strongest theories from the supplied theory candidates.

For each important theory:
- Explain the theory in simple language.
- Explain why it may apply.
- Connect the theory to specific evidence from the article.
- Explain what the theory helps us understand.
- Mention important limitations or uncertainties.

## 4. Comparing the Theories
Explain how the strongest theories complement or compete with one another.

## 5. Behavioral and Situational Interpretation
Discuss what the evidence suggests about opportunity, decision-making,
target selection, social context, control, learning, or other relevant
criminological factors.

Do not claim that these interpretations are certain unless the article
clearly supports them.

## 6. What the Article Does NOT Tell Us
Identify important information that is missing and explain why those
missing facts limit criminological conclusions.

## 7. Overall Assessment
Give a balanced conclusion about the strongest criminological explanation
supported by the available evidence.

Keep the report readable. Avoid unnecessary jargon. Define specialized
criminology terms when you use them.

Do not invent information that is not present in the article or supplied
knowledge base.
"""
    )
])


# ================================================================
# 19. CREATE THE LANGCHAIN ANALYSIS CHAIN
# ================================================================
#
# The "|" symbols create a simple LangChain pipeline:
#
# Prompt
#   |
#   v
# Qwen
#   |
#   v
# Plain text
#
# StrOutputParser turns the model response into normal Python text.
# ================================================================

report_chain = (
    REPORT_PROMPT
    | llm
    | StrOutputParser()
)


# ================================================================
# 20. RUN THE LLM ANALYSIS
# ================================================================

def generate_criminological_report(
    article,
    crime_types,
    entities,
    inference,
    selected_theories
):
    """
    Send the article, evidence, and selected theories to Qwen.
    """

    theory_context = build_theory_context(
        selected_theories
    )

    evidence_context = build_evidence_context(
        inference
    )

    # Convert entity lists into readable text.
    persons = ", ".join(
        entities.get(
            "persons",
            []
        )
    ) or "None detected"

    locations = ", ".join(
        entities.get(
            "locations",
            []
        )
    ) or "None detected"

    organizations = ", ".join(
        entities.get(
            "organizations",
            []
        )
    ) or "None detected"

    crime_type_text = ", ".join(
        crime_types
    ) or "No strong crime type detected"

    # Send everything through the LangChain pipeline.
    report = report_chain.invoke({

        "article": article,

        "crime_types": crime_type_text,

        "persons": persons,

        "locations": locations,

        "organizations": organizations,

        "evidence_context": evidence_context,

        "theory_context": theory_context
    })

    return report


# ================================================================
# 21. ENRICH TAXONOMY OUTPUT
# ================================================================

def enrich_taxonomy(
    crime_types,
    inference
):

    return {

        "crime_type": {

            "description": TAXONOMY[
                "crime_type"
            ][
                "description"
            ],

            "detected": crime_types,

            "evidence_scores": inference[
                "signal_scores"
            ]
        }
    }


# ================================================================
# 22. MAIN ANALYSIS FUNCTION
# ================================================================
#
# This function is now the complete pipeline.
#
# Think of it like a factory:
#
#     ARTICLE
#        |
#        +--> evidence engine
#        |
#        +--> zero-shot classifier
#        |
#        +--> entity extraction
#        |
#        +--> theory selection
#        |
#        +--> Qwen
#        |
#        v
#     FINAL ANALYSIS
# ================================================================

def classify_crime(
    headline,
    article
):

    # Put the headline and article together.
    full_text = (
        f"{headline}. {article}"
    )

    # ------------------------------------------------------------
    # STEP 1: Evidence-based inference
    # ------------------------------------------------------------

    inference = run_inference_engine(
        full_text
    )

    # ------------------------------------------------------------
    # STEP 2: Zero-shot crime classification
    # ------------------------------------------------------------

    candidate_labels = TAXONOMY[
        "crime_type"
    ][
        "values"
    ]

    zs_result = classifier(
        full_text,
        candidate_labels=candidate_labels,
        multi_label=True
    )

    model_scores = dict(
        zip(
            zs_result["labels"],
            zs_result["scores"]
        )
    )

    # Keep reasonably strong model predictions.
    filtered_model = {
        key: value
        for key, value in model_scores.items()
        if value >= 0.5
    }

    # ------------------------------------------------------------
    # STEP 3: Combine model classifications and evidence signals
    # ------------------------------------------------------------

    combined = (
        set(filtered_model.keys())
        |
        set(
            inference[
                "inferred_crime_types"
            ]
        )
    )

    final_scores = {}

    for tag in combined:

        final_scores[tag] = (
            model_scores.get(
                tag,
                0
            )
            +
            inference[
                "signal_scores"
            ].get(
                tag,
                0
            ) * 0.1
        )

    final_types = [
        crime_type
        for crime_type, _ in sorted(
            final_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]
    ]

    # ------------------------------------------------------------
    # STEP 4: Extract entities
    # ------------------------------------------------------------

    entities = extract_entities(
        full_text
    )

    # ------------------------------------------------------------
    # STEP 5: Select relevant criminology theories
    # ------------------------------------------------------------
    #
    # This happens BEFORE Qwen.
    #
    # This is our "smart filter."
    # ------------------------------------------------------------

    selected_theories = select_relevant_theories(
        full_text,
        inference["signal_scores"],
        MAX_THEORIES_FOR_LLM
    )

    # ------------------------------------------------------------
    # STEP 6: Prepare taxonomy information
    # ------------------------------------------------------------

    enriched_fields = enrich_taxonomy(
        final_types,
        inference
    )

    # ------------------------------------------------------------
    # STEP 7: Ask Qwen to write the report
    # ------------------------------------------------------------

    report = generate_criminological_report(
        article=full_text,
        crime_types=final_types,
        entities=entities,
        inference=inference,
        selected_theories=selected_theories
    )

    # ------------------------------------------------------------
    # STEP 8: Return everything
    # ------------------------------------------------------------

    return {

        "crime_types": final_types,

        "model_scores": {
            key: round(
                float(value),
                3
            )
            for key, value in model_scores.items()
        },

        "entities": entities,

        "inference": {
            **inference,

            "inferred_fields": enriched_fields
        },

        "selected_theories": selected_theories,

        "criminological_report": report
    }


# ================================================================
# 23. STREAMLIT USER INTERFACE
# ================================================================

st.set_page_config(
    page_title="CrimInsight Engine",
    layout="wide"
)


# ---------------------------------------------------------------
# Main title
# ---------------------------------------------------------------

st.title(
    "🚔 CrimInsight Engine"
)

st.write(
    "LLM-powered criminological analysis using "
    "evidence-based signals, criminology theories, "
    "LangChain, and Ollama."
)

st.write(
    "Paste a crime-related news article below. "
    "The application will first find evidence and "
    "relevant criminology theories, then ask Qwen "
    "to write a readable analytical report."
)


# ---------------------------------------------------------------
# Ollama status
# ---------------------------------------------------------------

st.sidebar.header(
    "⚙️ Analysis Settings"
)

st.sidebar.write(
    f"LLM model: `{OLLAMA_MODEL}`"
)

st.sidebar.write(
    "Theory selection: "
    "Evidence-based algorithm"
)

st.sidebar.write(
    "Report generation: "
    "LangChain + Ollama + Qwen"
)


# ---------------------------------------------------------------
# Article input
# ---------------------------------------------------------------

headline = st.text_input(
    "📰 Headline"
)

article = st.text_area(
    "📄 Article Body",
    height=300
)


# ---------------------------------------------------------------
# Analyze button
# ---------------------------------------------------------------

if st.button(
    "🔎 Analyze Article",
    type="primary"
):

    # -----------------------------------------------------------
    # Check that both fields contain something.
    # -----------------------------------------------------------

    if (
        not headline.strip()
        or
        not article.strip()
    ):

        st.warning(
            "Please enter both the headline and article."
        )

    else:

        full_text = (
            headline
            +
            ". "
            +
            article
        )

        # -------------------------------------------------------
        # Quick crime article check.
        # -------------------------------------------------------

        if not is_crime_article(
            full_text
        ):

            st.error(
                "This does not appear to be a crime-related article."
            )

        else:

            # ---------------------------------------------------
            # Run the complete analysis.
            # ---------------------------------------------------

            with st.spinner(
                "Running evidence analysis, selecting theories, "
                "and asking Qwen to write the report..."
            ):

                try:

                    result = classify_crime(
                        headline,
                        article
                    )

                except Exception as error:

                    st.error(
                        "The analysis could not be completed."
                    )

                    st.exception(
                        error
                    )

                    st.stop()

            # =================================================

            # ============================================================
            # 24. DISPLAY ANALYSIS RESULTS
            # ============================================================

            st.success("Analysis complete.")

            # ------------------------------------------------------------
            # Criminological Report
            # ------------------------------------------------------------

            st.header("📊 Criminological Analysis")

            report = result.get(
                "criminological_report",
                ""
            )

            if report:
                st.markdown(report)
            else:
                st.warning(
                    "The analysis completed, but no criminological report "
                    "was returned by the language model."
                )

            # ------------------------------------------------------------
            # Crime Types
            # ------------------------------------------------------------

            st.header("🚨 Detected Crime Types")

            crime_types = result.get(
                "crime_types",
                []
            )

            if crime_types:
                for crime_type in crime_types:
                    st.write(f"- {crime_type}")
            else:
                st.write("No strong crime types detected.")

            # ------------------------------------------------------------
            # Detected Entities
            # ------------------------------------------------------------

            st.header("👤 Detected Entities")

            entities = result.get(
                "entities",
                {}
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("People")
                people = entities.get("persons", [])

                if people:
                    for person in people:
                        st.write(f"- {person}")
                else:
                    st.write("None detected.")

            with col2:
                st.subheader("Locations")
                locations = entities.get("locations", [])

                if locations:
                    for location in locations:
                        st.write(f"- {location}")
                else:
                    st.write("None detected.")

            with col3:
                st.subheader("Organizations")
                organizations = entities.get("organizations", [])

                if organizations:
                    for organization in organizations:
                        st.write(f"- {organization}")
                else:
                    st.write("None detected.")

            # ------------------------------------------------------------
            # Evidence Engine
            # ------------------------------------------------------------

            st.header("🔎 Evidence Engine")

            inference = result.get(
                "inference",
                {}
            )

            signal_scores = inference.get(
                "signal_scores",
                {}
            )

            if signal_scores:
                st.subheader("Crime Signal Scores")

                sorted_signals = sorted(
                    signal_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )

                for signal, score in sorted_signals:
                    st.write(
                        f"**{signal}** — {score:.2f}"
                    )

            # ------------------------------------------------------------
            # Selected Criminology Theories
            # ------------------------------------------------------------

            st.header("🧠 Selected Criminology Theories")

            selected_theories = result.get(
                "selected_theories",
                []
            )

            if selected_theories:

                for theory in selected_theories:

                    theory_name = theory.get(
                        "name",
                        "Unnamed theory"
                    )

                    score = theory.get(
                        "score",
                        0
                    )

                    with st.expander(
                        f"{theory_name} — relevance score: {score}"
                    ):

                        st.write(
                            theory.get(
                                "description",
                                "No description available."
                            )
                        )

                        matched_keywords = theory.get(
                            "matched_keywords",
                            []
                        )

                        if matched_keywords:
                            st.write(
                                "**Matched article keywords:** "
                                + ", ".join(
                                    matched_keywords
                                )
                            )

                        signal_evidence = theory.get(
                            "signal_evidence",
                            []
                        )

                        if signal_evidence:
                            st.write(
                                "**Related crime signals:** "
                                + ", ".join(
                                    signal_evidence
                                )
                            )

            else:

                st.info(
                    "No criminology theories had sufficient evidence "
                    "to be selected."
                )

            # ------------------------------------------------------------
            # Debug information
            # ------------------------------------------------------------
            #
            # This can be useful while we are testing the application.
            # Remove or hide this later once everything is working.
            # ------------------------------------------------------------

            with st.expander("🔧 Technical Analysis Data"):

                st.json(result)

# streamlit run app-llm.py