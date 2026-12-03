import pdfplumber
import uuid
from typing import List, Dict


class TableAwareIngestion:
    def __init__(self, parent_max_tokens: int = 2048, child_max_tokens: int = 256):
        self.parent_max_tokens = parent_max_tokens
        self.child_max_tokens = child_max_tokens

    def process_pdf(self, pdf_path: str) -> List[Dict]:
        parent_documents = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                # 1. Page ka text aur tables alag-alag nikalo
                text = page.extract_text() or ""
                tables = page.extract_tables()

                # 2. Tables ko Markdown format mein badlo
                md_tables = []
                for table in tables:
                    if not table or len(table) < 2:
                        continue

                    headers = [str(c).replace('\n', ' ').strip() if c else "" for c in table[0]]
                    md = "| " + " | ".join(headers) + " |\n"
                    md += "| " + " | ".join(["---"] * len(headers)) + " |\n"

                    for row in table[1:]:
                        clean_row = [str(c).replace('\n', ' ').strip() if c else "" for c in row]
                        md += "| " + " | ".join(clean_row) + " |\n"

                    md_tables.append(md)

                # 3. Poora page ek parent chunk banega
                full_page_content = text + "\n\n" + "\n\n".join(md_tables)
                parent_id = str(uuid.uuid4())

                # 4. Table ki har row ek child chunk banegi
                child_chunks = []
                for table_idx, md in enumerate(md_tables):
                    lines = md.strip().split('\n')
                    if len(lines) > 2:
                        header = lines[0]
                        for row_line in lines[2:]:
                            child_id = str(uuid.uuid4())
                            child_content = f"Table context: {header}\nData row: {row_line}"
                            child_chunks.append({
                                "child_id": child_id,
                                "parent_id": parent_id,
                                "content": child_content,
                                "page": page_num
                            })

                parent_documents.append({
                    "parent_id": parent_id,
                    "content": full_page_content,
                    "metadata": {"page": page_num, "source": pdf_path},
                    "children": child_chunks
                })

        return parent_documents