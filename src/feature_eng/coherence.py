import numpy as np
from sentence_transformers import SentenceTransformer, util

def get_coherence_stats(content: dict, threshold: float = 0.1):
    """
    Analyzes the semantic coherence of a given text.
    """
    
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    scores = []
    low_coherence_count = 0

    for content in content.values():
        if not content: 
            continue
        text = str(content)

        # 2. Preprocessing: Split text into sentences
        # Filter out empty lines/whitespace
        sentences = [s.strip() for s in text.strip().split('\n') if s.strip()]
        
        # Edge Case: If text has fewer than 2 sentences, coherence cannot be calculated
        if len(sentences) < 2:
            return 0.0, 0

        # 3. Generate Embeddings
        embeddings = model.encode(sentences, convert_to_tensor=True)

        # 4. Calculate Scores
        
        
        for i in range(len(sentences) - 1):
            # Compute cosine similarity
            sim = util.cos_sim(embeddings[i], embeddings[i+1])
            score = sim.item()
            scores.append(score)
            
            # Check against threshold
            if score < threshold:
                low_coherence_count += 1

    # 5. Calculate Average
    average_score = np.mean(scores) if scores else 0.0
    
    return average_score, low_coherence_count