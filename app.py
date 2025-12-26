from flask import Flask, render_template, request, jsonify
import os
import json
import re
import requests
import base64

app = Flask(__name__)

HF_TOKEN = os.environ.get('HF_TOKEN', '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')

def analyze_images_with_hf(images_base64):
    """Analyse les images avec Hugging Face Inference API"""
    
    # Utiliser Llama Vision ou autre modele gratuit
    API_URL = "https://api-inference.huggingface.co/models/Salesforce/blip-image-captioning-large"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    
    descriptions = []
    
    for img_base64 in images_base64:
        if ',' in img_base64:
            img_base64 = img_base64.split(',')[1]
        
        image_bytes = base64.b64decode(img_base64)
        
        try:
            response = requests.post(API_URL, headers=headers, data=image_bytes, timeout=30)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    descriptions.append(result[0].get('generated_text', ''))
        except:
            pass
    
    # Maintenant utiliser un LLM pour analyser les descriptions
    combined_desc = " | ".join(descriptions) if descriptions else "vetement"
    
    # Utiliser Mistral ou autre LLM gratuit pour generer l'analyse
    LLM_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3"
    
    prompt = f"""<s>[INST] Tu es un expert Vinted. Analyse cette description d'image: "{combined_desc}"

Genere un JSON pour vendre sur Vinted:
{{
    "marque": "marque si identifiable ou Non identifiee",
    "type_produit": "type de vetement/article",
    "couleurs": ["couleur1"],
    "etat": "Bon etat",
    "taille": "Non visible",
    "titre": "titre accrocheur max 80 caracteres",
    "description": "description vendeuse 100-150 caracteres",
    "prix_min": 10,
    "prix_max": 25,
    "prix_suggere": 15,
    "categorie_vinted": "categorie",
    "mots_cles": ["mot1", "mot2"],
    "confiance": 70
}}

Reponds UNIQUEMENT avec le JSON, rien d'autre. [/INST]"""

    try:
        response = requests.post(
            LLM_URL,
            headers=headers,
            json={"inputs": prompt, "parameters": {"max_new_tokens": 500, "temperature": 0.3}},
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                text = result[0].get('generated_text', '')
                # Extraire le JSON
                json_match = re.search(r'\{[\s\S]*\}', text)
                if json_match:
                    return json.loads(json_match.group())
        
        # Si le LLM ne marche pas, retourner une analyse basique
        return create_basic_analysis(combined_desc)
        
    except Exception as e:
        return create_basic_analysis(combined_desc)


def create_basic_analysis(description):
    """Cree une analyse basique si l'API echoue"""
    
    desc_lower = description.lower()
    
    # Detection basique
    if 'jersey' in desc_lower or 'shirt' in desc_lower or 'maillot' in desc_lower:
        type_prod = "Maillot de sport"
        cat = "Sport"
    elif 'shoe' in desc_lower or 'sneaker' in desc_lower:
        type_prod = "Chaussures"
        cat = "Chaussures"
    elif 'jean' in desc_lower or 'pant' in desc_lower:
        type_prod = "Pantalon"
        cat = "Pantalons"
    elif 'jacket' in desc_lower or 'veste' in desc_lower:
        type_prod = "Veste"
        cat = "Vestes"
    else:
        type_prod = "Vetement"
        cat = "Vetements"
    
    # Detection couleur
    couleur = "Non identifiee"
    if 'red' in desc_lower or 'rouge' in desc_lower:
        couleur = "Rouge"
    elif 'blue' in desc_lower or 'bleu' in desc_lower:
        couleur = "Bleu"
    elif 'black' in desc_lower or 'noir' in desc_lower:
        couleur = "Noir"
    elif 'white' in desc_lower or 'blanc' in desc_lower:
        couleur = "Blanc"
    
    return {
        "marque": "Non identifiee",
        "type_produit": type_prod,
        "details": description,
        "couleurs": [couleur],
        "etat": "Bon etat",
        "taille": "Non visible",
        "matiere": "Non identifiable",
        "titre": f"{type_prod} {couleur} - Bon etat",
        "description": f"{type_prod} en {couleur.lower()} a vendre. Bon etat general. N'hesitez pas a me contacter pour plus d'infos!",
        "prix_min": 10,
        "prix_max": 25,
        "prix_suggere": 15,
        "categorie_vinted": cat,
        "mots_cles": [type_prod.lower(), couleur.lower(), "occasion"],
        "confiance": 60
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        images = data.get('images', [])
        
        if not images:
            return jsonify({"error": "Aucune image recue"}), 400
        
        if len(images) > 5:
            return jsonify({"error": "Maximum 5 images"}), 400
        
        result = analyze_images_with_hf(images)
        
        if "error" in result:
            return jsonify(result), 500
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Erreur serveur: {str(e)}"}), 500


@app.route('/health')
def health():
    return jsonify({"status": "healthy"}), 200


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
