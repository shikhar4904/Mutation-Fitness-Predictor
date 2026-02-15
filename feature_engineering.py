import pandas as pd
import torch
import esm
import time

# 1. Define the Wild-Type (WT) sequence for SARS-CoV-2 RBD
WT_SEQUENCE = "NITNLCPFGEVFNATRFASVYAWNRKRISNCVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGCVIAWNSNNLDSKVGGNYNYLYRLFRKSNLKPFERDISTEIYQAGSTPCNGVEGFNCYFPLQSYGFQPTNGVGYQPYRVVVLSFELLHAPATVCGPKKSTNLVKNKCVN"

# 2. Function to apply a single mutation
def apply_mutation(sequence, mutation_str):
    """
    Applies a single amino acid mutation to a sequence.
    Example: apply_mutation("ABC", "A1C") -> "CBC"
    """
    # Parse the mutation: e.g., "N501Y"
    original_aa = mutation_str[0]
    position = int(mutation_str[1:-1])
    new_aa = mutation_str[-1]
    
    # Position is 1-indexed in the paper, but Python is 0-indexed.
    # The sequence starts at residue 331, so subtract 331 to get the 0-based index.
    seq_index = position - 331 
    
    # Sanity check
    if seq_index < 0 or seq_index >= len(sequence):
        print(f"Error: Position {position} is out of bounds for the sequence.")
        return None
    if sequence[seq_index] != original_aa:
        print(f"Error: Wild-type mismatch at position {position}. Expected {original_aa}, found {sequence[seq_index]}.")
        return None
        
    # Apply mutation
    mutant_sequence = list(sequence)
    mutant_sequence[seq_index] = new_aa
    return "".join(mutant_sequence)

# 3. Load Model and Data
print("Loading ESM-2 model (esm2_t33_650M_UR50D)...")
# Using a medium-sized model for a good balance of performance and speed
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()
model.eval()  # Set model to evaluation mode

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Model loaded onto {device}.")

print("Loading processed mutation data...")
df = pd.read_csv("processed_rbd_mutations.csv")

# 4. Generate Embeddings
all_embeddings = []
data_for_model = []

print(f"Preparing {len(df)} mutant sequences...")
for index, row in df.iterrows():
    mutation = row['mutation']
    mutant_seq = apply_mutation(WT_SEQUENCE, mutation)
    
    if mutant_seq:
        # We'll store the sequence and its fitness scores together
        data_for_model.append({
            "label": mutation,
            "sequence": mutant_seq,
            "bind_score": row['bind_normalized'],
            "expr_score": row['expr_normalized']
        })

print("Generating embeddings... This will take some time.")
start_time = time.time()

# Batch process the sequences for efficiency
# You can adjust batch_size based on your computer's memory
batch_size = 10 
for i in range(0, len(data_for_model), batch_size):
    batch = data_for_model[i:i+batch_size]
    batch_labels = [item['label'] for item in batch]
    batch_seqs = [item['sequence'] for item in batch]
    
    # Prepare data for the model
    batch_data = [(label, seq) for label, seq in zip(batch_labels, batch_seqs)]
    _, _, batch_tokens = batch_converter(batch_data)
    batch_tokens = batch_tokens.to(device)

    # Get model output
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=False)
    
    # Get the embeddings (mean representation over the sequence length)
    # We remove the start/end tokens (BOS/EOS) before averaging
    embeddings = results["representations"][33]
    for j, (label, seq) in enumerate(batch_data):
        # Get embedding for this specific sequence, removing BOS/EOS tokens
        seq_embedding = embeddings[j, 1 : len(seq) + 1].mean(0).cpu().numpy()
        
        all_embeddings.append({
            "mutation": label,
            "embedding": seq_embedding,
            "bind_score": batch[j]['bind_score'],
            "expr_score": batch[j]['expr_score']
        })

    if (i + batch_size) % 100 == 0:
        print(f"Processed {i + batch_size} / {len(data_for_model)} sequences...")

end_time = time.time()
print(f"Embedding generation complete. Total time: {end_time - start_time:.2f} seconds.")

# 5. Save the final features and labels
print("Saving embeddings and scores...")
embedding_df = pd.DataFrame(all_embeddings)

# The 'embedding' column contains NumPy arrays, which are tricky for CSV.
# We'll split the array into separate columns: embedding_0, embedding_1, ...
embedding_features = pd.DataFrame(embedding_df['embedding'].to_list(),
                                  columns=[f"embed_{k}" for k in range(seq_embedding.shape[0])])

# Combine with mutation labels and scores
final_df = pd.concat([
    embedding_df[['mutation', 'bind_score', 'expr_score']],
    embedding_features
], axis=1)

OUTPUT_FILE = "final_model_input.csv"
final_df.to_csv(OUTPUT_FILE, index=False)

print(f"Success! Model input data saved to {OUTPUT_FILE}")
print(f"Final data shape: {final_df.shape}")