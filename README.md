# CrimInsight Engine

A web application designed to analyze news articles for crime-related content using AI, criminology theories, weighted evidence, and large language model (LLM) analysis.  
The current version combines traditional NLP and machine-learning techniques with **LangChain, Ollama, and Qwen 2.5** to produce evidence-grounded criminological analysis.

**Original idea and design:** Alexander Dave Flores Respicio  
**Code assistance:** ChatGPT

## Key Features

- **Crime Type Detection:** Automatically analyzes headlines and article bodies to identify potential crime types using both a zero-shot classification model and evidence-based crime signals.
- **Weighted Evidence Engine:** Detects crime-related keywords and signals using a weighted system that distinguishes stronger and weaker indicators. The evidence engine provides a transparent foundation for the subsequent analysis.
- **Entity Extraction:** Identifies people, locations, and organizations mentioned in the article using a named entity recognition (NER) model.
- **Criminology Theory Selection:** Scores criminology theories according to their relevance to the evidence and signals identified in the article. Rather than sending the entire criminology knowledge base to the LLM, the application selects the strongest candidate theories first.
- **LLM-Powered Criminological Analysis:** Uses **LangChain + Ollama + Qwen 2.5** to transform the article, detected evidence, crime types, entities, and selected criminology theories into a readable criminological analysis.
- **Evidence-Grounded Reasoning:** The LLM is instructed to distinguish reported facts from criminological interpretation, avoid unsupported assumptions, acknowledge uncertainty, and avoid treating theoretical explanations as definitive conclusions.
- **Interactive Analysis Output:** Presents the generated criminological report alongside detected crime types, entities, evidence scores, selected criminology theories, and technical analysis data.

## AI and Analysis Architecture

The current application uses a multi-stage analysis pipeline rather than relying exclusively on the LLM.

The general workflow is:

    Crime News Article
            |
            v
    Evidence & Signal Detection
            |
            +--------------------+
            |                    |
            v                    v
    Crime Classification     Entity Extraction
            |
            v
    Crime Signal Analysis
            |
            v
    Criminology Theory Scoring
            |
            v
    Relevant Theory Selection
            |
            v
    LangChain + Ollama + Qwen 2.5
            |
            v
    Criminological Analysis Report

This architecture combines deterministic evidence-based analysis, machine-learning models, and LLM-based reasoning.

The evidence and theory-selection stages provide the LLM with focused information before report generation. This helps keep the analysis grounded in the application's existing knowledge base while allowing the LLM to provide deeper interpretation and readable explanations.

## LLM Integration

The current version uses:

- **LangChain:** Provides the prompting and processing pipeline connecting the application to the language model.
- **Ollama:** Runs the language model locally and provides the interface between the Python application and Qwen.
- **Qwen 2.5:** Generates the final criminological analysis based on the article and the evidence supplied by the application's analysis engines.

The LLM is not responsible for every stage of the analysis. Instead, it acts primarily as the **reasoning and writing layer** after the application's evidence and theory-selection processes have been completed.

## Supporting Files

- `knowledge/crime_facts.json`: Database of crime facts, keywords, descriptions, and tags used for evidence-based analysis.
- `knowledge/crime_signal_taxonomy.json`: Taxonomy mapping crime types, signal information, and description metadata.
- `criminology/*.json`: JSON files containing criminology theories, descriptions, keywords, signal mappings, and supporting facts.
- `app-tf.py`: Earlier prototype of the CrimInsight Engine using a **hybrid intelligence analysis approach**. This version combined rule-based evidence and keyword analysis with machine-learning models for crime classification and entity extraction. It represents the earlier analytical foundation from which the current LLM-powered version was developed.
- `app-llm.py`: Current LLM-powered version of the CrimInsight Engine, incorporating **LangChain, Ollama, and Qwen 2.5** for criminological reasoning and report generation.

## Purpose & Impact

This project demonstrates how AI, NLP, machine learning, criminological theory, and large language models can be combined into a practical application for analyzing crime-related news articles.

The project is designed to demonstrate a layered approach to AI-assisted analysis:

1. **Evidence detection** identifies relevant signals in the article.
2. **Machine-learning models** assist with crime classification and entity extraction.
3. **Theory scoring** identifies criminological theories that are most relevant to the available evidence.
4. **LLM analysis** uses those results to produce a structured criminological interpretation.
5. **Human-readable output** presents both the underlying evidence and the resulting analysis.

The goal is not to replace professional criminological, investigative, or legal judgment, but to provide an experimental analytical framework that demonstrates how multiple forms of artificial intelligence can work together.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.  
**Note:** This project, including its core idea and implementation, was co-created by Alexander Dave Flores Respicio with ChatGPT as an assistant. Please credit the original authors when using or adapting this project.
