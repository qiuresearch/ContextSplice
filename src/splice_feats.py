# ---- Helper Functions ----
import math

import numpy as np

# ---- Onehot encoding dictionary ----
BASE_DICT = {'A': [1, 0, 0, 0],
             'C': [0, 1, 0, 0],
             'G': [0, 0, 1, 0],
             'T': [0, 0, 0, 1],
             'U': [0, 0, 0, 1],
             'N': [0, 0, 0, 0]}

def onehot_encode_CL(seq): # CL --> return in shape [C, L]
    return np.array([BASE_DICT.get(base.upper(), [0, 0, 0, 0]) for base in seq]).T


def decode_onehot_old(array):
    index_to_base = {tuple([1, 0, 0, 0]): 'A',
                     tuple([0, 1, 0, 0]): 'C',
                     tuple([0, 0, 1, 0]): 'G',
                     tuple([0, 0, 0, 1]): 'T',
                     tuple([0, 0, 0, 0]): 'N'}  # unknown or padding

    return ''.join(index_to_base.get(tuple(vec), 'N') for vec in array.T)


def decode_onehot(onehot_vec, dim=0, idx2base=np.array(['A', 'C', 'G', 'T', 'N'])):
    """ Decode one-hot encoded vector to string sequence.
    Args:
        onehot_vec: np.ndarray, one-hot encoded array
        dim: int, dimension representing bases
        idx2base: np.ndarray, mapping from index to base, with the last representing all zeros
    """
    onehot_idx = np.argmax(onehot_vec, axis=dim)
    onehot_idx[np.sum(onehot_vec, axis=dim) == 0] = len(idx2base) - 1  # set 'N' for all-zero columns
    return ''.join(idx2base[onehot_idx])


def reverse_complement(seq):
    complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'N': 'N'}
    return ''.join(complement.get(base, 'N') for base in reversed(seq))


def sprinkle_sites_on_sequence(gene_sites, n_classes=4, sample_idx=None, total_samples=None, debug=False,
        type2label={'donor': 1, 'acceptor': 2, 'hybrid': 3, 'none': 0, 'null': 0, 'unk': 0, 'unknown': 0}):
    """ Convert splice site positions and labels into vectors aligned with the RNA sequence
        Make sure that cls_pos and psi_pos are 0-based!
        sample_idx: int or array-like, sample index or indices to select from cls_type
        total_samples: int, total number of samples for the sequence (only necessary when cls_type is empty) (zero for no samples)
        type2label: dict, mapping from splice site type to classification label
    """

    seq_len = len(gene_sites['seq'])

    if len(gene_sites['cls_type']) == 0:
        
        if isinstance(sample_idx, (int, np.integer)) or total_samples == 0:
            seq_cls = np.zeros(seq_len, dtype=int)
            seq_cls_odds = np.zeros(seq_len, dtype=float)
            seq_cls_mask = np.ones(seq_len, dtype=int)
            
            seq_psi = np.zeros(seq_len, dtype=float)
            seq_psi_std = np.zeros(seq_len, dtype=float)
            seq_psi_mask = np.ones(seq_len, dtype=int)
        else:
            if total_samples is None:
                raise ValueError("total_samples must be provided when cls_type is empty!")
                
            n_samples = total_samples if sample_idx is None else len(sample_idx)
            seq_cls = np.zeros((seq_len, n_samples), dtype=int)
            seq_cls_odds = np.zeros((seq_len, n_samples), dtype=float)
            seq_cls_mask = np.ones((seq_len, n_samples), dtype=int)
            
            seq_psi = np.zeros((seq_len, n_samples), dtype=float)
            seq_psi_std = np.zeros((seq_len, n_samples), dtype=float)
            seq_psi_mask = np.ones((seq_len, n_samples), dtype=int)
    
    elif isinstance(gene_sites['cls_type'][0], str): # Get the only sample and return cls and psi as 1D arrays
        if sample_idx is not None and sample_idx != 0:
            raise ValueError("sample_idx must be 0 or None when cls_type contains one sample only!")
        
        seq_cls = np.zeros(seq_len, dtype=int)
        seq_cls_odds = np.zeros(seq_len, dtype=float)
        seq_cls_mask = np.ones(seq_len, dtype=int)
        
        seq_cls[gene_sites['cls_pos']] = np.array([type2label[site_type.lower()] for site_type in gene_sites['cls_type']])
        seq_cls_odds[gene_sites['cls_pos']] = gene_sites['cls_odds']

        seq_psi = np.zeros(seq_len, dtype=float)
        seq_psi_std = np.zeros(seq_len, dtype=float)
        seq_psi_mask = np.ones(seq_len, dtype=int)

        seq_psi[gene_sites['psi_pos']] = gene_sites['psi']
        seq_psi_std[gene_sites['psi_pos']] = gene_sites['psi_std']
        
    elif sample_idx is None: # Get all samples and return cls and psi as 2D arrays
        n_samples = len(gene_sites['cls_type'][0])
        seq_cls = np.zeros((seq_len, n_samples), dtype=int)
        seq_cls_odds = np.zeros((seq_len, n_samples), dtype=float)
        seq_cls_mask = np.ones((seq_len, n_samples), dtype=int)

        seq_cls[gene_sites['cls_pos']] = np.array([[type2label[site_type.lower()] for site_type in site_types] for site_types in gene_sites['cls_type']])
        seq_cls_odds[gene_sites['cls_pos']] = [np.array(cls_odds) for cls_odds in gene_sites['cls_odds']]

        seq_psi = np.zeros((seq_len, n_samples), dtype=float)
        seq_psi_std = np.zeros((seq_len, n_samples), dtype=float)
        seq_psi_mask = np.ones((seq_len, n_samples), dtype=int)

        seq_psi[gene_sites['psi_pos']] = [np.asarray(psi) for psi in gene_sites['psi']]
        seq_psi_std[gene_sites['psi_pos']] = [np.asarray(psi_std) for psi_std in gene_sites['psi_std']]
        
    elif isinstance(sample_idx, (int, np.integer)): # Get one sample and return cls and psi as 1D arrays
        if sample_idx >= len(gene_sites['cls_type'][0]):
            raise ValueError("sample_idx is out of range")
        
        seq_cls = np.zeros(seq_len, dtype=int)
        seq_cls_odds = np.zeros(seq_len, dtype=float)
        seq_cls_mask = np.ones(seq_len, dtype=int)
        
        seq_cls[gene_sites['cls_pos']] = np.array([type2label[site_type[sample_idx].lower()] for site_type in gene_sites['cls_type']])
        seq_cls_odds[gene_sites['cls_pos']] = [cls_odd[sample_idx] for cls_odd in gene_sites['cls_odds']]

        seq_psi = np.zeros(seq_len, dtype=float)
        seq_psi_std = np.zeros(seq_len, dtype=float)
        seq_psi_mask = np.ones(seq_len, dtype=int)

        seq_psi[gene_sites['psi_pos']] = [psi[sample_idx] for psi in gene_sites['psi']]
        seq_psi_std[gene_sites['psi_pos']] = [psi_std[sample_idx] for psi_std in gene_sites['psi_std']]

    else: # Get multiple samples and return cls and psi as 2D arrays
        if max(sample_idx) >= len(gene_sites['cls_type'][0]):
            raise ValueError("sample_idx is out of range")

        n_samples = len(sample_idx)
        seq_cls = np.zeros((seq_len, n_samples), dtype=int)
        seq_cls_odds = np.zeros((seq_len, n_samples), dtype=float)
        seq_cls_mask = np.ones((seq_len, n_samples), dtype=int)

        seq_cls[gene_sites['cls_pos']] = np.array([[type2label[site_types[i].lower()] for i in sample_idx] for site_types in gene_sites['cls_type']])
        seq_cls_odds[gene_sites['cls_pos']] = np.array([[cls_odds[i] for i in sample_idx] for cls_odds in gene_sites['cls_odds']])

        seq_psi = np.zeros((seq_len, n_samples), dtype=float)
        seq_psi_std = np.zeros((seq_len, n_samples), dtype=float)
        seq_psi_mask = np.ones((seq_len, n_samples), dtype=int)

        seq_psi[gene_sites['psi_pos']] = np.array([[psi[i] for i in sample_idx] for psi in gene_sites['psi']])
        seq_psi_std[gene_sites['psi_pos']] = np.array([[psi_std[i] for i in sample_idx] for psi_std in gene_sites['psi_std']])

    seq_psi = np.nan_to_num(seq_psi, nan=0.0)
    seq_psi_std = np.nan_to_num(seq_psi_std, nan=0.0)
    seq_cls_odds = np.nan_to_num(seq_cls_odds, nan=0.0)

    return {'seq': gene_sites['seq'],
            'cls': seq_cls if n_classes > 3 else np.clip(seq_cls, 0, n_classes - 1),  # binary classification if n_classes <= 3
            'cls_odds': seq_cls_odds,
            'cls_mask': seq_cls_mask,
            'psi': seq_psi,
            'psi_std': seq_psi_std,
            'psi_mask': seq_psi_mask,
            }


def get_crop_feats_from_single_seq(seq_feat, stochastic_crops=True,
                                   crop_size=5000, flank_size=5000,
                                   min_cls_sites=0, min_psi_usage=0.0,
                                   debug=False):
    """ Generate crop features for a single RNA transcript by croping the sequence
    Args:
        rna_feats: dict, output of sprinkle_sites_onto_vectors
        num_crops: int, number of crops to generate, if None, generate all possible crops
        crop_size: int, size of the crop (excluding flanking regions)
        flank_size: int, size of the flanking regions on each side
        min_cls_sites: int, minimum number of splice sites in the crop to be included
        min_psi_usage: float, minimum total usage (psi) in the crop to be included
        debug: bool, whether to print debug information
    """
    seq = seq_feat['seq']
    seq_len = len(seq)

    half_crop_size = crop_size // 2
    if stochastic_crops:
        num_crops = max(1, int(math.ceil(seq_len / crop_size)))
        crop_centers = np.random.randint(0, seq_len, size=num_crops, dtype=np.int32)
        crop_starts = crop_centers - half_crop_size
    else:
        crop_starts = np.arange(0, seq_len, crop_size, dtype=np.int32)
    crop_ends = crop_starts + crop_size
    
    crop_starts = np.clip(crop_starts, 0, seq_len)
    crop_ends = np.clip(crop_ends, 0, seq_len)

    if debug:
        print(f"Seq Length: {seq_len}\ncrop starts: {crop_starts}\ncrop ends: {crop_ends}")

    # dtypes set to be correct for model input
    # caution: lower precisions used for saving .h5 files whenever possible
    if 'cls' in seq_feat and "psi" in seq_feat:
        seq_cls = seq_feat['cls'].astype(np.int64)
        seq_cls_odds = seq_feat['cls_odds'].astype(np.float32)
        seq_cls_mask = seq_feat['cls_mask'].astype(np.int32)
        seq_psi = seq_feat['psi'].astype(np.float32)
        seq_psi_std = seq_feat['psi_std'].astype(np.float32)
        seq_psi_mask = seq_feat['psi_mask'].astype(np.int32)
    else:
        print("Missing 'cls' or 'psi' in seq_feat, using default values of ZEROS.")
        seq_cls = np.zeros(seq_len, dtype=np.int64)
        seq_cls_odds = np.zeros(seq_len, dtype=np.float32)
        seq_cls_mask = np.zeros(seq_len, dtype=np.int32)
        seq_psi = np.zeros(seq_len, dtype=np.float32)
        seq_psi_std = np.zeros(seq_len, dtype=np.float32)
        seq_psi_mask = np.zeros(seq_len, dtype=np.int32)

    crop_feats = []
    total_size = crop_size + 2 * flank_size
    for crop_start, crop_end in zip(crop_starts, crop_ends):

        if min_cls_sites and np.count_nonzero(seq_cls[crop_start:crop_end]) < min_cls_sites:
            # print(f"Skipping gene_id: {train_feat['gene_id']}; start: {train_feat['start']}; end: {train_feat['end']} with <= {min_cls_sites} splice sites!")
            continue

        if min_psi_usage and np.count_nonzero(seq_psi[crop_start:crop_end]) < min_psi_usage:
            # print(f"Skipping gene_id: {train_feat['gene_id']}; start: {train_feat['start']}; end: {train_feat['end']} with <= {min_psi_usage} usage!")
            continue

        # crop_end - crop_start <= crop_size always (< if gene is shorter than crop_size)
        crop_feat = {'crop_start': crop_start, 'crop_end': crop_end}

        # seq_start and seq_end include flanking regions
        seq_start = max(0, crop_start - flank_size)
        seq_end = min(seq_len, crop_end + flank_size)

        pad_size = total_size - (seq_end - seq_start)
        left_pad = flank_size - (crop_start - seq_start)
        left_pad += half_crop_size - (crop_end - crop_start) // 2 # center the crop
        right_pad = pad_size - left_pad
        
        # pad with 'N's if needed for input X
        crop_feat['seq'] = 'N' * left_pad + seq[seq_start:seq_end] + 'N' * right_pad
        crop_feat['seq_onehot'] = onehot_encode_CL(crop_feat['seq']).astype(np.float32)  # shape [4, total_size]

        pad_widths = ((left_pad, right_pad),) + ((0, 0),) * (seq_cls.ndim - 1)
        crop_feat['cls'] = np.pad(seq_cls[seq_start:seq_end], pad_widths, mode='constant', constant_values=0)[flank_size:flank_size + crop_size]
        crop_feat['cls_odds'] = np.pad(seq_cls_odds[seq_start:seq_end], pad_widths, mode='constant', constant_values=0.)[flank_size:flank_size + crop_size]
        crop_feat['cls_mask'] = np.pad(seq_cls_mask[seq_start:seq_end], pad_widths, mode='constant', constant_values=-100)[flank_size:flank_size + crop_size]

        crop_feat['psi'] = np.pad(seq_psi[seq_start:seq_end], pad_widths, mode='constant', constant_values=0.)[flank_size:flank_size + crop_size]
        crop_feat['psi_std'] = np.pad(seq_psi_std[seq_start:seq_end], pad_widths, mode='constant', constant_values=0.)[flank_size:flank_size + crop_size]
        crop_feat['psi_mask'] = np.pad(seq_psi_mask[seq_start:seq_end], pad_widths, mode='constant', constant_values=-100)[flank_size:flank_size + crop_size]

        if seq_cls.ndim > 1: # move the sequence dimension to the end
            crop_feat['cls'] = np.moveaxis(crop_feat['cls'], 0, -1)
            crop_feat['cls_odds'] = np.moveaxis(crop_feat['cls_odds'], 0, -1)
            crop_feat['cls_mask'] = np.moveaxis(crop_feat['cls_mask'], 0, -1)
            crop_feat['psi'] = np.moveaxis(crop_feat['psi'], 0, -1)
            crop_feat['psi_std'] = np.moveaxis(crop_feat['psi_std'], 0, -1)
            crop_feat['psi_mask'] = np.moveaxis(crop_feat['psi_mask'], 0, -1)
            
        # target Y only has the middle crop_size region excluding flanks
        # crop_feat['cls'] = crop_feat['cls'][flank_size:flank_size + crop_size]
        # crop_feat['cls_odds'] = crop_feat['cls_odds'][flank_size:flank_size + crop_size]
        # crop_feat['cls_mask'] = crop_feat['cls_mask'][flank_size:flank_size + crop_size] # not used currently
        # crop_feat['psi'] = crop_feat['psi'][flank_size:flank_size + crop_size]
        # crop_feat['psi_std'] = crop_feat['psi_std'][flank_size:flank_size + crop_size]
        # crop_feat['psi_mask'] = crop_feat['psi_mask'][flank_size:flank_size + crop_size] # not used currently

        # parts of Y labels may be padding if the entire sequence is shorter than crop_size
        # train_feat['crop_mask'] = np.zeros(crop_size, dtype=np.int32)
        # the actual start of the seq[start:end] within the crop_size region of seq
        # y_start = left_pad + (crop_start - seq_start) - flank_size
        # y_end = y_start + (crop_end - crop_start)
        # train_feat['crop_mask'][y_start:y_end] = 1

        crop_feats.append(crop_feat)

    return crop_feats


def make_blocks_no_Pad(start, end, chrom, genome, PADDING=5000, BLOCK_SIZE = 15000):
    region_start = max(0, start - PADDING)
    region_end = end + PADDING
    sequence = genome[chrom][region_start:region_end].seq.upper()
    
    blocks = []
    for i in range(0, len(sequence) - BLOCK_SIZE + 1, PADDING):
        block_seq = sequence[i:i + BLOCK_SIZE]
        blocks.append((region_start + i, region_start + i + BLOCK_SIZE, block_seq))
    return blocks


def make_blocks_Pad(start, end, chrom, genome, PADDING=5000, BLOCK_SIZE=15000):
    ### pad make blocks, very important for 
    ### if region < block_size
    
    region_start = max(0, start - PADDING)
    region_end = end + PADDING
    sequence = genome[chrom][region_start:region_end].seq.upper()

    blocks = []
    if len(sequence) < BLOCK_SIZE:
        # Pad with Ns to reach BLOCK_SIZE
        pad_len = BLOCK_SIZE - len(sequence)
        padded_seq = sequence + 'N' * pad_len
        blocks.append((region_start, region_start + BLOCK_SIZE, padded_seq))
    else:
        # Standard sliding window
        for i in range(0, len(sequence) - BLOCK_SIZE + 1, PADDING):
            block_seq = sequence[i:i + BLOCK_SIZE]
            blocks.append((region_start + i, region_start + i + BLOCK_SIZE, block_seq))
    return blocks


def make_blocks(start, end, chrom, genome, FIXED_PADDING=5000, BLOCK_SIZE=15000):
    """
    Create blocks of sequence for a region. Uses dynamic padding if region is short;
    otherwise uses fixed padding and sliding window.

    Args:
        start (int): Start coordinate of region.
        end (int): End coordinate of region.
        chrom (str): Chromosome name.
        genome (pyfaidx.Fasta): Loaded genome object.
        BLOCK_SIZE (int): Desired block size.
        FIXED_PADDING (int): Padding to apply for long regions.

    Returns:
        List of (block_start, block_end, sequence) tuples.
    """
    
    region_len = abs(end - start)

    if region_len <= BLOCK_SIZE:
        # Case 1: Short region → apply dynamic padding
        pad_total = max(0, BLOCK_SIZE - region_len)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left

        region_start = max(0, start - pad_left)
        region_end = end + pad_right

        sequence = genome[chrom][region_start:region_end].seq.upper()
        if len(sequence) < BLOCK_SIZE:
            sequence += 'N' * (BLOCK_SIZE - len(sequence))

        return [(region_start, region_end, sequence)]

    else:
        # Case 2: Long region → fixed padding and sliding window
        region_start = max(0, start - FIXED_PADDING)
        region_end = end + FIXED_PADDING

        full_seq = genome[chrom][region_start:region_end].seq.upper()
        blocks = []

        for i in range(0, len(full_seq) - BLOCK_SIZE + 1, FIXED_PADDING):
            block_seq = full_seq[i:i + BLOCK_SIZE]
            block_start = region_start + i
            block_end = block_start + BLOCK_SIZE
            blocks.append((block_start, block_end, block_seq))

        return blocks


def assign_labels(block_start, block_end, psi_dict, PADDING=5000, BLOCK_SIZE = 15000):
    labels = np.zeros((BLOCK_SIZE, 3))  # 12 for 1 tissue (spliced/unspliced/usage) x 4 tissues
    labels[:, 0] = 1 ## default unspliced site for all
    mid_start = PADDING
    mid_end = BLOCK_SIZE - PADDING

    for pos, psi in psi_dict.items():
        if block_start <= pos < block_end:
            rel_pos = pos - block_start
            if 0 <= rel_pos < BLOCK_SIZE:
                # For this example: tissue is heart → positions 0–2
                labels[rel_pos, 0] = 1 if psi < 0.1 else 0
                labels[rel_pos, 1] = 0 if psi < 0.1 else 1
                labels[rel_pos, 2] = 0 if psi < 0.1 else psi
    #return labels[mid_start:mid_end]  # Return only the middle 5000
    return labels.T  # Return Full


