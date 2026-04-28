import json

nb = json.load(open('notebooks/03_dense_retrieval.ipynb'))
print('✓ Valid notebook JSON')
print(f'✓ Total cells: {len(nb["cells"])}')
print(f'✓ Code cells: {len([c for c in nb["cells"] if c["cell_type"]=="code"])}')
print(f'✓ Markdown cells: {len([c for c in nb["cells"] if c["cell_type"]=="markdown"])}')

