import time
import pickle

from sf_gru_pose_attention import SFGRU as BaseSFGRU, scaled_dot_product_attention
from tensorflow.keras.layers import Input, Dense, Dropout, Lambda, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K


class SFGRUOtherModalAttention(BaseSFGRU):
    """
    SF-GRU variant where each modality attends to the concatenation of all other modalities.

    Architecture:
    1. Encode each modality independently with GRU (keeping sequences)
    2. For each modality, build query from itself and keys/values from all other modalities
    3. Concatenate attended modality outputs
    4. Pass through a final GRU for temporal fusion
    """

    def stacked_rnn(self, data_types, data_sizes, attention_on='other_modal'):
        network_inputs = []
        modality_sequences = []

        for i in range(len(data_sizes)):
            data_type = data_types[i]
            input_layer = Input(shape=data_sizes[i], name='input_' + data_type)
            network_inputs.append(input_layer)
            encoded_seq = self._gru(name='enc_' + data_type, r_sequence=True)(input_layer)
            modality_sequences.append(encoded_seq)

        attended_sequences = self._apply_other_modal_attention(
            modality_sequences,
            data_types,
            name='other_modal_attention'
        )

        x = Concatenate(axis=2, name='concat_other_modal_attended')(attended_sequences)
        x = self._gru(name='final_gru', r_sequence=False)(x)

        model_output = Dense(1, activation='sigmoid', name='output_dense')(x)
        net_model = Model(inputs=network_inputs, outputs=model_output)
        net_model.summary()
        return net_model

    def _apply_other_modal_attention(self, modality_sequences, data_types, name='other_modal_attention'):
        """
        For each modality, use that modality as query and the concatenation of all other
        modalities as key/value context.
        """
        attended_sequences = []
        feature_dim = int(modality_sequences[0].shape[-1])

        for i, modality in enumerate(modality_sequences):
            data_type = data_types[i]
            other_modalities = [m for j, m in enumerate(modality_sequences) if j != i]

            if len(other_modalities) == 1:
                context = other_modalities[0]
            else:
                context = Concatenate(axis=2, name=data_type + '_context_concat')(other_modalities)

            query = Dense(feature_dim, name=data_type + '_query')(modality)
            key = Dense(feature_dim, name=data_type + '_key')(context)
            value = Dense(feature_dim, name=data_type + '_value')(context)

            attended = Lambda(
                scaled_dot_product_attention,
                output_shape=(None, feature_dim),
                name=data_type + '_cross_attention'
            )([query, key, value])

            fused = Lambda(
                lambda inp: (inp[0] + inp[1]) / K.sqrt(K.cast(2.0, K.floatx())),
                output_shape=(None, feature_dim),
                name=data_type + '_residual'
            )([modality, attended])

            fused = Dense(feature_dim, activation='relu', name=data_type + '_fusion_dense')(fused)
            fused = Dropout(0.1, name=data_type + '_fusion_dropout')(fused)
            attended_sequences.append(fused)

        return attended_sequences
