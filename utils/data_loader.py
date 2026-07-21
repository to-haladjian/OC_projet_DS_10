# utils/data_loader.py
import os
import requests
import zipfile
import io
from pathlib import Path
from typing import List, Dict, Optional, Union
import logging
import logfire
import numpy as np
from pydantic import ValidationError
from tqdm import tqdm

from .models import SourceDocument

# --- Optional OCR imports (see requirements-ocr.txt) ---
try:
    import fitz  # PyMuPDF
    from PIL import Image
    import easyocr

    # Initialize the EasyOCR reader once
    logging.info("Initializing the EasyOCR reader...")
    reader = easyocr.Reader(['en', 'fr'])
    logging.info("EasyOCR reader initialized.")

except ImportError as e:
    logging.warning(f"OCR modules (PyMuPDF, Pillow, easyocr) not installed or failed: {e}. PDF OCR will be unavailable.")
    fitz = None
    Image = None
    easyocr = None
    reader = None
except Exception as e:
    logging.error(f"Unexpected error while loading OCR modules/model: {e}")
    fitz = None
    Image = None
    easyocr = None
    reader = None

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Text extraction helpers ---

def extract_text_from_pdf_with_ocr(file_path: str) -> Optional[str]:
    """Extract text from a PDF using OCR (EasyOCR)."""
    if not fitz or not reader:
        logging.warning("OCR modules/model unavailable. Cannot run OCR.")
        return None

    text_content = []
    try:
        doc = fitz.open(file_path)
        for page_num in tqdm(range(len(doc)), desc=f"OCR of {os.path.basename(file_path)}"):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # upscale for better OCR
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            try:
                img_np = np.array(img)
                results = reader.readtext(img_np)
                page_text = "\n".join([res[1] for res in results])
                text_content.append(page_text)
            except Exception as ocr_e:
                logging.error(f"OCR error on page {page_num + 1} of {file_path}: {ocr_e}")
                continue

        doc.close()
        full_text = "\n".join(text_content).strip()
        if full_text:
            logging.info(f"Text extracted via OCR from PDF: {file_path} ({len(full_text)} characters)")
            return full_text
        else:
            logging.warning(f"No significant text extracted via OCR from {file_path}.")
            return None
    except Exception as e:
        logging.error(f"Failed to open or OCR the PDF {file_path}: {e}")
        return None

def extract_text_from_pdf(file_path: str) -> Optional[str]:
    """Extract text from a PDF, falling back to OCR when little text is found."""
    try:
        from PyPDF2 import PdfReader
        pdf_reader = PdfReader(file_path)
        text = "".join(page.extract_text() + "\n" for page in pdf_reader.pages if page.extract_text())

        if len(text.strip()) < 100:  # almost nothing extracted: likely a scanned PDF
            logging.info(f"Little text found in {file_path} via standard extraction ({len(text.strip())} characters). Trying OCR...")
            ocr_text = extract_text_from_pdf_with_ocr(file_path)
            if ocr_text:
                return ocr_text
            else:
                logging.warning(f"OCR did not produce significant text for {file_path} either.")
                return text  # return the little text found, possibly empty

        logging.info(f"Text extracted from PDF: {file_path} ({len(text)} characters)")
        return text
    except Exception as e:
        logging.error(f"PDF extraction error {file_path}: {e}. Trying OCR as a last resort...")
        ocr_text = extract_text_from_pdf_with_ocr(file_path)
        if ocr_text:
            return ocr_text
        else:
            logging.warning(f"OCR did not produce significant text after standard extraction failed for {file_path}.")
            return None


def extract_text_from_docx(file_path: str) -> Optional[str]:
    """Extract text from a Word DOCX file."""
    try:
        import docx
        doc = docx.Document(file_path)
        text = "\n".join(para.text for para in doc.paragraphs if para.text)
        logging.info(f"Text extracted from DOCX: {file_path} ({len(text)} characters)")
        return text
    except Exception as e:
        logging.error(f"DOCX extraction error {file_path}: {e}")
        return None

def extract_text_from_txt(file_path: str) -> Optional[str]:
    """Extract text from a plain text file."""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        logging.info(f"Text extracted from TXT: {file_path} ({len(text)} characters)")
        return text
    except Exception as e:
        logging.error(f"TXT extraction error {file_path}: {e}")
        return None

def extract_text_from_csv(file_path: str) -> Optional[str]:
    """Extract text from a CSV file (stringified DataFrame)."""
    try:
        import pandas as pd
        try:
            df = pd.read_csv(file_path)
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding='latin1')  # common alternative encoding
        except Exception as read_e:
            logging.warning(f"CSV read error {file_path}: {read_e}. Trying ';' separator")
            try:
                df = pd.read_csv(file_path, sep=';')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, sep=';', encoding='latin1')
            except Exception as read_e2:
                logging.error(f"Cannot read CSV {file_path}: {read_e2}")
                return None

        text = df.to_string()
        logging.info(f"Text extracted from CSV: {file_path} ({len(text)} characters)")
        return text
    except ImportError:
        logging.warning("Pandas not installed. Cannot read CSV files.")
        return None
    except Exception as e:
        logging.error(f"CSV extraction error {file_path}: {e}")
        return None

def extract_text_from_excel(file_path: str) -> Optional[Union[str, Dict[str, str]]]:
    """Extract the text of every sheet of an Excel file."""
    try:
        import pandas as pd
        excel_file = pd.ExcelFile(file_path)
        sheets_data = {}
        for sheet_name in excel_file.sheet_names:
            df = excel_file.parse(sheet_name)
            sheets_data[sheet_name] = df.to_string()

        logging.info(f"Text extracted from {len(sheets_data)} sheet(s) in Excel: {file_path}")
        # Single sheet: return the text directly for backward compatibility
        if len(sheets_data) == 1:
            return list(sheets_data.values())[0]
        return sheets_data
    except ImportError:
        logging.warning("Pandas or openpyxl not installed. Cannot read Excel files.")
        return None
    except Exception as e:
        logging.error(f"Excel extraction error {file_path}: {e}")
        return None

# --- Loading helpers ---

def download_and_extract_zip(url: str, output_dir: str) -> bool:
    """Download a ZIP file from a URL and extract it."""
    if not url:
        logging.warning("No URL provided for download.")
        return False
    try:
        logging.info(f"Downloading data from {url}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            logging.info(f"Extracting content into {output_dir}...")
            z.extractall(output_dir)
        logging.info("Download and extraction finished.")
        return True
    except requests.exceptions.RequestException as e:
        logging.error(f"Download error: {e}")
        return False
    except zipfile.BadZipFile:
        logging.error("The downloaded file is not a valid ZIP.")
        return False
    except Exception as e:
        logging.error(f"Unexpected error during download/extraction: {e}")
        return False

@logfire.instrument("index.load_documents", extract_args=True)
def load_and_parse_files(input_dir: str) -> List[Dict[str, any]]:
    """
    Recursively load and parse the files of a directory.
    Returns a list of dicts, one per document.

    Traced as the `index.load_documents` span: number of files read, skipped,
    rejected by validation, and total characters extracted.
    """
    documents = []
    skipped_files = 0
    empty_files = 0
    input_path = Path(input_dir)
    if not input_path.is_dir():
        logging.error(f"Input directory '{input_dir}' does not exist.")
        logfire.error("Input directory does not exist", input_dir=input_dir)
        return []

    logging.info(f"Walking source directory: {input_dir}")
    for file_path in input_path.rglob("*.*"):
        if file_path.is_file():
            relative_path = file_path.relative_to(input_path)
            source_folder = relative_path.parts[0] if len(relative_path.parts) > 1 else "root"
            ext = file_path.suffix.lower()

            logging.debug(f"Processing file: {relative_path} (source folder: {source_folder})")

            extracted_content = None
            if ext == ".pdf":
                extracted_content = extract_text_from_pdf(str(file_path))
            elif ext == ".docx":
                extracted_content = extract_text_from_docx(str(file_path))
            elif ext == ".txt":
                extracted_content = extract_text_from_txt(str(file_path))
            elif ext == ".csv":
                extracted_content = extract_text_from_csv(str(file_path))
            elif ext in [".xlsx", ".xls"]:
                extracted_content = extract_text_from_excel(str(file_path))
            else:
                logging.warning(f"Unsupported file type ignored: {relative_path}")
                skipped_files += 1
                continue

            if not extracted_content:
                logging.warning(f"No content could be extracted from {relative_path}")
                logfire.warn("No content extracted", source=str(relative_path))
                empty_files += 1
                continue

            # A dict means several Excel sheets: create one document per sheet
            if isinstance(extracted_content, dict):
                for sheet_name, text in extracted_content.items():
                    documents.append({
                        "page_content": text,
                        "metadata": {
                            "source": f"{str(relative_path)} (Feuille: {sheet_name})",
                            "filename": file_path.name,
                            "sheet": sheet_name,
                            "category": source_folder,
                            "full_path": str(file_path.resolve())
                        }
                    })
            else:  # every other file type
                documents.append({
                    "page_content": extracted_content,
                    "metadata": {
                        "source": str(relative_path),
                        "filename": file_path.name,
                        "category": source_folder,
                        "full_path": str(file_path.resolve())
                    }
                })

    # Pydantic gate: only structurally valid, non-empty documents may enter
    # the indexing pipeline. Invalid ones are dropped and reported.
    valid_documents = []
    rejected = 0
    for doc in documents:
        try:
            validated = SourceDocument.model_validate(doc)
            valid_documents.append(validated.model_dump())
        except ValidationError as e:
            source = doc.get("metadata", {}).get("source", "unknown")
            rejected += 1
            logging.warning(f"Document '{source}' rejected by validation: {e.error_count()} error(s) - {e.errors()[0]['msg']}")
            logfire.warn("Document rejected by validation", source=source,
                         n_errors=e.error_count(), first_error=e.errors()[0]["msg"])

    total_chars = sum(len(d["page_content"]) for d in valid_documents)
    logfire.info(
        "Documents loaded and validated",
        n_valid=len(valid_documents),
        n_parsed=len(documents),
        n_rejected=rejected,
        n_skipped_unsupported=skipped_files,
        n_empty=empty_files,
        total_chars=total_chars,
    )
    logging.info(f"{len(valid_documents)}/{len(documents)} documents loaded, parsed and validated.")
    return valid_documents
