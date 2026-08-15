import time
import pickle

from sf_gru_pose_attention import SFGRU as BaseSFGRU, scaled_dot_product_attention
from tensorflow.keras.layers import Input, Dense, GRU, Dropout, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K


class SFGRUModalityFusion(BaseSFGRU):
    """SF-GRU variant that fuses modality encodings with attention."""

    def stacked_rnn(self, data_types, data_sizes, attention_on='fusion'):
        """
        Build a model where each modality is encoded separately and then fused with
        self-attention across modalities.
        """
        network_inputs = []
        modality_encodings = []

        for i in range(len(data_sizes)):
            data_type = data_types[i]
            input_layer = Input(shape=data_sizes[i], name='input_' + data_type)
            network_inputs.append(input_layer)

            encoded = self._gru(name='enc_' + data_type, r_sequence=False)(input_layer)
            modality_encodings.append(encoded)

        # Stack encoded modalities into a single tensor of shape [batch, modalities, features]
        x = Lambda(lambda tensors: K.stack(tensors, axis=1), name='stack_modalities')(modality_encodings)

        # Apply attention to fuse modality representations
        x = self._apply_modality_fusion_attention(x, name='fusion_attention')

        # Aggregate fused modality outputs into a single feature vector
        x = Lambda(lambda y: K.mean(y, axis=1), name='fusion_mean')(x)

        model_output = Dense(1, activation='sigmoid', name='output_dense')(x)
        net_model = Model(inputs=network_inputs, outputs=model_output)
        net_model.summary()
        return net_model

    def _apply_modality_fusion_attention(self, x, name='fusion_attention', num_heads=4):
        """
        Apply self-attention across modality encodings.
        """
        feature_dim = int(x.shape[-1])

        query = Dense(feature_dim, name=name + '_query')(x)
        key = Dense(feature_dim, name=name + '_key')(x)
        value = Dense(feature_dim, name=name + '_value')(x)

        attention_output = Lambda(
            scaled_dot_product_attention,
            output_shape=(None, None, feature_dim),
            name=name + '_attention'
        )([query, key, value])

        x_normalized = Lambda(
            lambda inp: (inp[0] + inp[1]) / K.sqrt(K.cast(2.0, K.floatx())),
            output_shape=(None, None, feature_dim),
            name=name + '_residual'
        )([x, attention_output])

        x_out = Dense(feature_dim, activation='relu', name=name + '_output')(x_normalized)
        x_out = Dropout(0.1, name=name + '_dropout')(x_out)
        return x_out
