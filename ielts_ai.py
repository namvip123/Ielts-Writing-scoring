import language_tool_python
from transformers import DistilBertTokenizer, DistilBertModel
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import re
import pandas as pd
from datetime import datetime
import os

# Initialize grammar checker and DistilBERT
tool = language_tool_python.LanguageTool('en-US')
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertModel.from_pretrained('distilbert-base-uncased')

# Input IELTS Writing Task 2 prompt and essay
print("Nhập đề bài IELTS Writing Task 2 (nhấn Enter khi xong):")
prompt = input()

print("\nNhập bài viết IELTS của bạn (dùng Enter hai lần để tách đoạn, nhập 'DONE' để kết thúc):")
lines = []
while True:
    line = input()
    if line.strip().upper() == 'DONE':
        break
    lines.append(line)

sample_essay = '\n'.join(lines).strip()

# Function to get DistilBERT embeddings for text
def get_embeddings(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

# Function to check off-topic
def check_off_topic(essay, prompt):
    prompt_embedding = get_embeddings(prompt)
    essay_embedding = get_embeddings(essay)
    similarity = cosine_similarity([prompt_embedding], [essay_embedding])[0][0]
    return similarity < 0.7, similarity  # (is_off_topic, similarity_score)

# Function to evaluate IELTS Writing
def evaluate_ielts_writing(essay, prompt):
    ta_score = 5.0
    off_topic, similarity = check_off_topic(essay, prompt)
    if not off_topic:
        ta_score += 1.5 if similarity > 0.85 else 0.5
    word_count = len(essay.split())
    if word_count > 250:
        ta_score += 0.5
    if "example" in essay.lower() or "for instance" in essay.lower():
        ta_score += 0.5

    cc_score = 5.0
    paragraphs = essay.split('\n\n')
    if len(paragraphs) >= 3:
        cc_score += 1.0
    linking_words = ['for example', 'secondly', 'in conclusion', 'to start with', 'furthermore']
    for word in linking_words:
        if word in essay.lower():
            cc_score += 0.5
    sentences = [s.strip() for s in essay.split('.') if s.strip()]
    if len(sentences) > 3:
        sentence_embeddings = [get_embeddings(s) for s in sentences]
        coherence_scores = [cosine_similarity([sentence_embeddings[i]], [sentence_embeddings[i+1]])[0][0] for i in range(len(sentence_embeddings)-1)]
        if np.mean(coherence_scores) > 0.75:
            cc_score += 0.5

    lr_score = 5.0
    unique_words = set(re.findall(r'\b\w+\b', essay.lower()))
    if len(unique_words) > 100:
        lr_score += 1.0
    academic_words = ['significant', 'advantage', 'disadvantage', 'crucial', 'promote']
    if any(word in essay.lower() for word in academic_words):
        lr_score += 0.5
    word_freq = {}
    for word in essay.lower().split():
        word_freq[word] = word_freq.get(word, 0) + 1
    if max(word_freq.values()) < 10:
        lr_score += 0.5

    gra_score = 5.0
    matches = tool.check(essay)
    if len(matches) < 10:
        gra_score += 1.0
    complex_sentences = sum(1 for sent in sentences if len(sent.split()) > 15)
    if complex_sentences > 3:
        gra_score += 0.5
    if any('complex' in str(match).lower() for match in matches):
        gra_score += 0.5

    band_score = round((ta_score + cc_score + lr_score + gra_score) / 4, 1)
    return {
        'Task Achievement': min(ta_score, 9.0),
        'Coherence and Cohesion': min(cc_score, 9.0),
        'Lexical Resource': min(lr_score, 9.0),
        'Grammatical Range and Accuracy': min(gra_score, 9.0),
        'Band Score': band_score,
        'Grammar Errors': matches,
        'Off Topic': off_topic,
        'Similarity Score': similarity
    }

# Function to correct grammar
def correct_grammar(essay):
    matches = tool.check(essay)
    corrected_essay = essay
    for match in reversed(matches):
        if match.replacements:
            start = match.offset
            end = match.offset + match.errorLength
            corrected_essay = corrected_essay[:start] + match.replacements[0] + corrected_essay[end:]
    return corrected_essay

# Function to generate model answer
def generate_model_answer(essay, prompt):
    paragraphs = essay.split('\n\n')
    main_ideas = []
    for para in paragraphs:
        sentences = [s.strip() for s in para.split('.') if s.strip()]
        if sentences:
            sentence_embeddings = [get_embeddings(s) for s in sentences]
            para_embedding = get_embeddings(para)
            similarities = [cosine_similarity([para_embedding], [s_emb])[0][0] for s_emb in sentence_embeddings]
            main_idea = sentences[similarities.index(max(similarities))]
            main_ideas.append(main_idea)

    is_discuss_both_views = "discuss both views" in prompt.lower()
    is_opinion = "your opinion" in prompt.lower()

    model_answer = []
    topic = prompt.split('.')[0].lower()
    intro = f"The issue of {topic} has generated considerable debate in recent years. "
    if is_discuss_both_views:
        intro += "While some individuals advocate for one perspective, others support a contrasting viewpoint. "
    if is_opinion:
        intro += "In this essay, I will examine both sides of the argument and present my own perspective."
    else:
        intro += "This essay will explore both perspectives in detail."
    model_answer.append(intro.strip())

    if len(main_ideas) > 1:
        body1 = f"To begin with, one compelling argument is that {main_ideas[0].lower()}. "
        body1 += f"For example, this is evident in situations where {main_ideas[0].lower().replace('is', 'leads to').replace('are', 'result in')}. "
        body1 += "This perspective highlights the benefits of such an approach, as it often enhances efficiency and effectiveness in relevant contexts. "
        body1 += "Furthermore, evidence suggests that adopting this view can lead to significant positive outcomes when implemented with care."
        model_answer.append(body1.strip())

    if len(main_ideas) > 2:
        body2 = f"Conversely, an alternative perspective posits that {main_ideas[1].lower()}. "
        body2 += f"For instance, this view is supported by scenarios where {main_ideas[1].lower().replace('is', 'results in').replace('are', 'lead to')}. "
        body2 += "This argument emphasizes potential challenges, such as reduced engagement or adverse effects in specific areas. "
        body2 += "As a result, proponents of this view advocate for a more cautious or balanced approach to the issue."
        model_answer.append(body2.strip())

    conclusion = "In conclusion, both perspectives offer valuable insights into the issue. "
    if is_opinion:
        conclusion += "However, I believe that a balanced approach, which integrates the strengths of both views, is the most effective way forward. "
    conclusion += f"Addressing {topic} requires careful consideration to maximize its benefits while minimizing potential drawbacks."
    model_answer.append(conclusion.strip())

    return '\n\n'.join(model_answer)

# Evaluate essay
results = evaluate_ielts_writing(sample_essay, prompt)
corrected_essay = correct_grammar(sample_essay)
model_answer = generate_model_answer(sample_essay, prompt)

# Save results to local CSV
output_file = 'results.csv'
timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
grammar_errors = "; ".join([f"{m.message}: {m.replacements}" for m in results['Grammar Errors']])

data = {
    'Timestamp': timestamp,
    'Prompt': prompt,
    'Original Essay': sample_essay,
    'Corrected Essay': corrected_essay,
    'Task Achievement': results['Task Achievement'],
    'Coherence and Cohesion': results['Coherence and Cohesion'],
    'Lexical Resource': results['Lexical Resource'],
    'Grammatical Range and Accuracy': results['Grammatical Range and Accuracy'],
    'Band Score': results['Band Score'],
    'Off Topic': 'Lạc đề' if results['Off Topic'] else 'Không lạc đề',
    'Similarity Score': results['Similarity Score'],
    'Grammar Errors': grammar_errors,
    'Model Answer': model_answer
}

df = pd.DataFrame([data])
if os.path.exists(output_file):
    df.to_csv(output_file, mode='a', header=False, index=False)
else:
    df.to_csv(output_file, mode='w', header=True, index=False)

# Print results
print("=== IELTS Writing Feedback ===\n")
print(f"Task Achievement: {results['Task Achievement']}/9.0")
print(f"Coherence and Cohesion: {results['Coherence and Cohesion']}/9.0")
print(f"Lexical Resource: {results['Lexical Resource']}/9.0")
print(f"Grammatical Range and Accuracy: {results['Grammatical Range and Accuracy']}/9.0")
print(f"Overall Band Score: {results['Band Score']}/9.0")
print(f"Off-Topic Check: {'Lạc đề' if results['Off Topic'] else 'Không lạc đề'} (Similarity: {results['Similarity Score']:.2f})\n")

print("=== Grammar Corrections ===\n")
for match in results['Grammar Errors']:
    print(f"Error: {match.message}\nSuggestion: {match.replacements}\n")

print("=== Corrected Essay ===\n")
print(corrected_essay + "\n")

print("=== Model Answer ===\n")
print(model_answer)

print(f"\n=== Results Saved ===\nKết quả đã được lưu vào: {output_file}")
