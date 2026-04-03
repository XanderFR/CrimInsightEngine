# CrimInsight Engine

A web application designed to analyze news articles for crime-related content using AI, criminology theories, and weighted intelligence.  
The app provides an interactive platform for detecting crime types, extracting evidence, identifying involved entities, and offering criminological insights.

**Original idea and design:** Alexander Dave Flores Respicio  
**Code assistance:** ChatGPT

## Key Features
- **Crime Type Detection:** Automatically scans headlines and article bodies to identify potential crimes, using AI and keyword-based inference.  
- **Weighted Evidence Engine:** Highlights high, medium, and low signals in the text to determine the strength of each crime-related indicator.  
- **Entity Extraction:** Identifies people, locations, and organizations mentioned in the article.  
- **Criminological Analysis:** Applies criminology theories to explain why certain patterns in the article correspond to known crime theories.  
- **Interactive Inference Output:** Shows model scores, detected signals, inferred crime types, and criminological insights in a structured, easy-to-read format.

## Supporting Files
- `knowledge/crime_facts.json`: Database of crime facts, keywords, and tags used for evidence-based analysis.  
- `knowledge/crime_signal_taxonomy.json`: Taxonomy mapping for crime types, signal strength, and description metadata.  
- `criminology/*.json`: JSON files containing various criminology theories and supporting facts.

## Purpose & Impact
This project demonstrates the integration of AI, NLP, and criminological theory into a practical web application for analyzing crime-related news articles.

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.  
**Note:** This project, including its core idea and implementation, was co-created by Alexander Dave Flores Respicio with ChatGPT as an assistant. Please credit the original authors when using or adapting this project.