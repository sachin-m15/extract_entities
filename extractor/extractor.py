import fitz  # PyMuPDF
import csv
import sys
import json
from dotenv import load_dotenv
import time  # <-- NEW: To handle rate limits

# --- LangChain Imports ---
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter  # <-- NEW

# --- Configuration ---
PDF_FILE_PATH = "PDF for Python LLM (1).pdf"  # I'm using the one from your logs
CSV_OUTPUT_PATH = "extraction_results.csv"
MODEL_NAME = "llama-3.3-70b-versatile"

# --- Load Environment Variables ---
load_dotenv()

# -----------------------------------------------------------------
#   Define the data structure (No change)
# -----------------------------------------------------------------

class Relation(BaseModel):
    """A single PAN_Of relation."""
    pan: str = Field(description="The 10-character PAN string")
    relation: str = Field(description="Must always be 'PAN_Of'")
    entity_name: str = Field(description="The name of the person or organisation")
    entity_type: str = Field(description="The type of entity, e.g., 'Name' or 'Organisation'")

class ExtractionOutput(BaseModel):
    """A list of all extracted PAN_Of relations from the text."""
    relations: list[Relation] = Field(description="A list of extracted PAN_Of relations")

# -----------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    # ... (This function is unchanged) ...
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except Exception as e:
        print(f"Error reading PDF file '{pdf_path}': {e}")
        sys.exit(1)

# --- THIS FUNCTION IS NOW MODIFIED ---
def call_llm_with_langchain(text: str) -> list:
    """
    Calls the Groq API via LangChain to extract structured data.
    NOW HANDLES CHUNKING.
    """
    
    # 1. Initialize the LLM (No change)
    try:
        llm = ChatGroq(model_name=MODEL_NAME, temperature=0.1)
    except Exception as e:
        print(f"Error initializing Groq: {e}")
        return []

    # 2. Set up our Pydantic parser (No change)
    parser = PydanticOutputParser(pydantic_object=ExtractionOutput)
    
    # 3. Create the prompt template (No change)
    prompt_template = """
    You are an expert data extraction assistant.
    Your task is to extract entities and relations from the provided text.
    The entities to extract are: Organisation, Name, PAN.
    The relation to extract is: PAN_Of (linking a PAN to a Name or Organisation).

    {format_instructions}

    You must only output a JSON object that matches the instructions.
    Do not include any other text, markdown, or explanations.

    ---
    Text to analyze:
    {text}
    """
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    # 4. Create the chain (No change)
    chain = prompt | llm | parser
    
    # 5. --- NEW: SPLIT THE TEXT ---
    # We use a 10,000 character chunk size. This is arbitrary, but
    # it's small enough to *definitely* be under the 12,000 token limit.
    # Overlap helps to not cut off a relation in the middle.
    print("Document is large. Splitting into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000, 
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    print(f"Document split into {len(chunks)} chunks.")
    
    all_relations = []  # To store results from all chunks
    
    # 6. --- NEW: LOOP AND PROCESS CHUNKS ---
    try:
        for i, chunk in enumerate(chunks):
            print(f"--- Processing chunk {i+1}/{len(chunks)} ---")
            
            # Invoke the chain for the *current chunk*
            result = chain.invoke({"text": chunk})
            
            chunk_relations = [rel.dict() for rel in result.relations]
            print(f"Found {len(chunk_relations)} relations in this chunk.")
            all_relations.extend(chunk_relations)

            # --- IMPORTANT: RATE LIMITING ---
            # Wait 5 seconds between requests to be polite to the TPM limit.
            if i < len(chunks) - 1:
                print("Waiting 5 seconds to respect rate limits...")
                time.sleep(5)
        
        # De-duplicate results (in case overlap caused double-counting)
        # We use a set of tuples to find unique relations
        unique_relations_set = {
            (rel['pan'], rel['entity_name']): rel for rel in all_relations
        }
        deduplicated_relations = list(unique_relations_set.values())
        
        print(f"Total unique relations found: {len(deduplicated_relations)}")
        return deduplicated_relations
        
    except Exception as e:
        print(f"\nError: Could not invoke LangChain model during chunk processing.")
        print(f"Details: {e}")
        return [] # Return whatever we've found so far (or empty)

# ... (The write_to_csv and main functions are unchanged) ...

def write_to_csv(data: list, csv_file_path: str):
    """Writes the extracted data to a CSV file."""
    
    if not data:
        print("No data to write to CSV.")
        return

    headers = ["Entity (PAN)", "Relation", "Entity (Person)"]
    
    with open(csv_file_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        
        for item in data:
            pan = item.get("pan", "N/A")
            relation = item.get("relation", "N/A")
            entity_name = item.get("entity_name", "N/A")
            
            writer.writerow([pan, relation, entity_name])

def main():
    """Main execution flow."""
    # I'm using the full path from your log to be safe
    full_pdf_path = "/home/sachin/extractor/PDF for Python LLM (1).pdf"
    
    print(f"1. Starting extraction from '{full_pdf_path}'...")
    document_text = extract_text_from_pdf(full_pdf_path)
    
    if not document_text:
        print("Could not extract text from PDF. Exiting.")
        return

    print("2. Extracted text. Sending to Groq via LangChain...")
    extracted_relations = call_llm_with_langchain(document_text)
    
    if not extracted_relations:
        print("3. No relations were extracted by the model.")
    else:
        print(f"3. Successfully extracted {len(extracted_relations)} relations.")

    print(f"4. Writing results to '{CSV_OUTPUT_PATH}'...")
    write_to_csv(extracted_relations, CSV_OUTPUT_PATH)
    
    print("\n✅ Process complete.")
    print(f"Check '{CSV_OUTPUT_PATH}' for the results.")

if __name__ == "__main__":
    main()