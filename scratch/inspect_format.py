import re

with open(r'C:\Users\user\.gemini\antigravity-ide\brain\03dc3159-bdaf-490a-b3a5-a84b6fac4a55\.system_generated\steps\549\content.md', 'r', encoding='utf-8') as f:
    raw = f.read()

print('Has table:', bool(re.search(r'"table"', raw)))
print('Has image:', bool(re.search(r'"image"', raw)))

# Find any table or complex structures
matches = re.findall(r'"tableCell"|"inlineObject"|"embeddedObject"', raw)
print('Structural elements:', matches[:10])
