import time
import pickle

from sf_gru_pose_attention import SFGRU as BaseSFGRU, scaled_dot_product_attention
from tensorflow.keras.layers import Input, Dense, GRU, Dropout, Lambda, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K


class SFGRUCrossModalAttention(BaseSFGRU):
    """
    SF-GRU variant with cross-modal attention at each timestep.
    
    Architecture:
    1. Encode each modality separately with GRU (keeping sequences)
    2. Apply cross-attention between modalities at each timestep
    3. Concatenate attended sequences
    4. Pass through final GRU for temporal fusion
    """

    def stacked_rnn(self, data_types, data_sizes, attention_on='cross_modal'):
        """
        Build a model that:
        - Encodes each modality independently with GRU (return_sequences=True)
        - Applies cross-modal self-attention at each timestep
        - Concatenates all modality sequences
        - Processes with final GRU
        """
        network_inputs = []
        modality_sequences = []

        # Step 1: Encode each modality independently with GRU (keeping sequences)
        for i in range(len(data_sizes)):
            data_type = data_types[i]
            input_layer = Input(shape=data_sizes[i], name='input_' + data_type)
            network_inputs.append(input_layer)

            # Encode with GRU, return sequences for timestep-level processing
            encoded_seq = self._gru(
                name='enc_' + data_type, 
                r_sequence=True
            )(input_layer)
            modality_sequences.append(encoded_seq)

        # Step 2: Apply cross-modal attention at each timestep
        attended_sequences = self._apply_cross_modal_attention_timestep(
            modality_sequences, 
            data_types,
            name='temporal_self_attention'
        )

        # Step 3: Concatenate all attended sequences
        x = Concatenate(axis=2, name='concat_attended_modalities')(attended_sequences)

        # Step 4: Final GRU for temporal fusion across all modalities
        x = self._gru(
            name='final_gru',
            r_sequence=False
        )(x)

        model_output = Dense(1, activation='sigmoid', name='output_dense')(x)
        net_model = Model(inputs=network_inputs, outputs=model_output)
        net_model.summary()
        return net_model

    def _apply_cross_modal_attention_timestep(self, modality_sequences, data_types, name='cross_modal'):
        """
        Apply cross-modal attention by concatenating all sequences and applying
        attention, then extracting individual modality contributions.
        Simpler design to avoid pickling issues with complex Lambda closures.
        
        :param modality_sequences: List of encoded modality sequences
        :param data_types: List of modality names (for layer naming)
        :param name: Name prefix for attention layers
        :return: List of attended sequences with same shape as input
        """
        num_modalities = len(modality_sequences)
        feature_dim = int(modality_sequences[0].shape[-1])
        
        # Concatenate all modality sequences along feature axis
        # [batch, timesteps, features_modality_i] -> [batch, timesteps, sum(features)]
        concatenated = Concatenate(axis=2, name=name + '_concat')(modality_sequences)
        concat_dim = feature_dim * num_modalities
        
        # Apply attention to the concatenated representation
        query = Dense(concat_dim, name=name + '_query')(concatenated)
        key = Dense(concat_dim, name=name + '_key')(concatenated)
        value = Dense(concat_dim, name=name + '_value')(concatenated)
        
        # Compute scaled dot-product attention on temporal dimension
        def compute_temporal_attention(inputs):
            q, k, v = inputs
            # q, k, v shape: [batch, timesteps, concat_dim]
            # Compute attention over timesteps for each batch element
            scores = K.batch_dot(q, K.permute_dimensions(k, [0, 2, 1]))
            scores = scores / K.sqrt(K.cast(concat_dim, K.floatx()))
            attention_weights = K.softmax(scores, axis=-1)
            attention_weights = K.dropout(attention_weights, level=0.1)
            attended = K.batch_dot(attention_weights, v)
            return attended
        
        attended_concat = Lambda(
            compute_temporal_attention,
            output_shape=(None, concat_dim),
            name=name + '_attention'
        )([query, key, value])
        
        # Project back to modality-specific feature dimensions and split
        attended_sequences = []
        for i in range(num_modalities):
            start_idx = i * feature_dim
            end_idx = (i + 1) * feature_dim
            
            # Extract modality-specific slice from concatenated attended output
            modality_name = data_types[i]  # <-- key line

            modality_slice = Lambda(
                lambda x, s=start_idx, e=end_idx: x[:, :, s:e],
                output_shape=(None, feature_dim),
                name=f"{modality_name}_attention"
            )(attended_concat)
            
            attended_sequences.append(modality_slice)
        
        return attended_sequences
