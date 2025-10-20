"""
PDF Text Extraction Utility (Alternative Data Source)

This module provides utilities to extract text from PDF files in the "Books ML"
directory. Currently not used for the health facts LLM, but available as an
alternative data source for training if external documents are available.

Usage:
    python download_data.py
    
This will:
    1. Scan the "Books ML" directory for PDF files
    2. Extract text from all PDFs
    3. Combine extracted text into data.txt for model training
    
Note:
    Currently the project uses generate_health_facts.py to generate synthetic
    training data instead. This utility can be used if real training data is available.
"""

import pdfplumber
import os


def extract_text_from_pdf(pdf_path):
    """
    Extract text content from a single PDF file.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        str: Concatenated text from all pages, separated by newlines
        
    Raises:
        pdfplumber.exceptions.PDFException: If PDF is invalid or corrupted
    """
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def main():
    """
    Main function: Extract text from all PDFs and save to data.txt
    
    Process:
    1. Check if "Books ML" folder exists
    2. Iterate through all PDF files in the folder
    3. Extract text from each PDF
    4. Combine all text into single file
    5. Save to data.txt for model training
    """
    folder_path = "Books ML"
    texts = []
    
    if not os.path.exists(folder_path):
        print(f"⚠️  Folder '{folder_path}' does not exist.")
        print(f"Create '{folder_path}' directory and add PDF files to extract data.")
        return
    
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(folder_path, filename)
            print(f"Extracting text from: {filename}")
            try:
                text = extract_text_from_pdf(pdf_path)
                if text:
                    texts.append(text)
                    print(f"  ✓ Successfully extracted {len(text)} characters")
            except Exception as e:
                print(f"  ✗ Error processing {filename}: {e}")
    
    if not texts:
        print("No PDFs found or no text extracted.")
        return
    
    full_text = '\n\n'.join(texts)
    

    with open('data.txt', 'w', encoding='utf-8') as f:
        f.write(full_text)
    
    print()
    print("=" * 70)
    print(f"✓ Extraction complete!")
    print(f"  • PDFs processed: {len(texts)}")
    print(f"  • Total characters: {len(full_text):,}")
    print(f"  • Output file: data.txt")
    print("=" * 70)


if __name__ == '__main__':
    main()
