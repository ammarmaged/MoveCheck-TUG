import re
import json

with open(r'C:\Users\user\.gemini\antigravity-ide\brain\03dc3159-bdaf-490a-b3a5-a84b6fac4a55\.system_generated\steps\549\content.md', 'r', encoding='utf-8') as f:
    content = f.read()

# In Google Docs HTML view, text chunks are often in DOCS_modelChunk = [{"ty":"is", "s":"..."}, ...]
matches = re.findall(r'"ty":"is","s":"(.*?)"', content)
if not matches:
    matches = re.findall(r'"s":"([^"]+)"', content)

print("Found matches:", len(matches))
doc_text = "".join(matches).replace('\\n', '\n')
print("Total length:", len(doc_text))

with open('scratch/doc_text.txt', 'w', encoding='utf-8') as f_out:
    f_out.write(doc_text)

print("Saved to scratch/doc_text.txt")
print("\n--- SAMPLE PREVIEW ---")
print(doc_text[:2000])
