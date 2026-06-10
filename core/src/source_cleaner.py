import re

def clean_source_title(raw_title: str) -> str:
    """
    Cleans a raw source title by removing file extensions, hashes, 
    archive labels, and repeated separators.
    
    Examples:
    Raw: Advances in Financial Machine Learning -- Marcos Lopez de Prado -- 2018 -- cj5 -- 2ebe092c37fd33d3631fbd6110cc696d -- Anna’s Archive
    Clean: Advances in Financial Machine Learning, Marcos Lopez de Prado, 2018
    
    Raw: 2025 CFA Level I Volume 3 Financial Statement Analysis - Anna’s Archive.pdf
    Clean: 2025 CFA Level I Volume 3 Financial Statement Analysis
    """
    if not raw_title:
        return ""

    # 1. Remove common file extensions
    title = re.sub(r'\.(pdf|epub|txt|md)$', '', raw_title, flags=re.IGNORECASE)
    
    # 2. Remove "Anna’s Archive" (various quotes and suffixes)
    title = re.sub(r'[-\s]*Anna[’\']s Archive.*$', '', title, flags=re.IGNORECASE)
    
    # 3. Remove common hash patterns (hex strings of 8, 32, or 64 chars)
    # Often found after separators or at the end
    title = re.sub(r'--\s*[0-9a-f]{8,}\s*', '', title, flags=re.IGNORECASE)
    title = re.sub(r'\b[0-9a-f]{32,}\b', '', title, flags=re.IGNORECASE)
    
    # 4. Remove small technical tags like "cj5" or similar 2-4 char alphanumeric strings between separators
    title = re.sub(r'--\s*[a-z0-9]{2,4}\s*(?=--|$)', '', title, flags=re.IGNORECASE)
    
    # 5. Handle separators
    # Split by '--' or '-' if it's used as a separator
    parts = re.split(r'\s*--\s*|\s+-\s+', title)
    
    # Filter out empty parts or parts that are just numbers/hashes we missed
    clean_parts = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # If part is just a hash-like hex string, skip it
        if re.match(r'^[0-9a-f]{8,}$', p, re.IGNORECASE):
            continue
        clean_parts.append(p)
    
    # 6. Join with comma for a cleaner look
    result = ", ".join(clean_parts)
    
    # 7. Final cleanup of whitespace and trailing commas
    result = re.sub(r'\s+', ' ', result).strip()
    result = re.sub(r',\s*,', ',', result)
    result = result.strip(', ')
    
    return result

if __name__ == "__main__":
    # Quick tests
    test_cases = [
        "Advances in Financial Machine Learning -- Marcos Lopez de Prado -- 2018 -- cj5 -- 2ebe092c37fd33d3631fbd6110cc696d -- Anna’s Archive",
        "2025 CFA Level I Volume 3 Financial Statement Analysis - Anna’s Archive.pdf",
        "Introduction to Algorithms Fourth Edition.epub",
        "The Pragmatic Programmer_ Your Journey To Mastery, 20th -- Hunt, Andrew; Thomas, David -- 20th anniversary edition, 2020;2019 -- Addison-Wesley -- 9780135956977 -- c263bdab9f7701f2a6776c2722483a3c -- Anna’s Archive"
    ]
    for tc in test_cases:
        print(f"RAW:   {tc}")
        print(f"CLEAN: {clean_source_title(tc)}\n")
