from keras import Model
from keras.models import Sequential
from keras.layers import Layer, Flatten, Dense, Input, Conv1D, MaxPooling1D, AveragePooling1D, LSTM
from keras.layers import BatchNormalization, Add, Activation, GRU, Reshape, Dropout, Multiply
from keras.layers import MultiHeadAttention, LayerNormalization, GlobalMaxPooling1D, Embedding, Attention
from keras.optimizers import Adam, RMSprop


def neuralnetwork(func_model):
    def new_func_model(attacker):
        input_dim = attacker.profile_traces.shape[1]
        label_shape = attacker.profile_label.shape
        # 调用原函数获取模型，注意这个模型已经有一系列层，并且有输入和输出
        base_model = func_model(input_dim, attacker.activation)
        # 现在，我们以base_model的输出作为输入，添加新的层
        x = base_model.output
        # 根据标签形状确定输出层的激活函数和损失函数
        if len(label_shape) == 2:
            activation, loss = "sigmoid", "binary_crossentropy"
        else:
            activation, loss = "softmax", "categorical_crossentropy"
        # 添加一个全连接层作为输出层
        predictions = Dense(attacker.output_class, activation=activation)(x)
        # 创建新的模型，输入为base_model的输入，输出为predictions
        model = Model(inputs=base_model.input, outputs=predictions)
        optimizer = RMSprop(learning_rate=attacker.learning_rate)
        model.compile(loss=loss, optimizer=optimizer, metrics=['accuracy'])
        return model
    return new_func_model


@neuralnetwork
def DLNW_MLP1(input_dim, activation):
    inputs = Input(shape=(input_dim,))
    x = Dense(200, activation=activation)(inputs)
    x = Dense(200, activation=activation)(x)
    x = Dense(200, activation=activation)(x)
    x = Dense(200, activation=activation)(x)
    x = Dense(200, activation=activation)(x)
    model = Model(inputs, x)
    model.summary()
    return model

@neuralnetwork
def DLNW_MLP2(input_dim, activation):
    model = Sequential()
    model.add(Dense(200, input_dim=input_dim, activation=activation))
    model.add(Dense(120, activation=activation))
    model.add(Dense(40, activation=activation))
    model.add(Dense(40, activation=activation))
    return model

@neuralnetwork
def DLNW_CNN1(input_dim, activation):
    inputs = Input(shape=(input_dim, 1))
    x = Conv1D(64, 11, activation=activation, padding='same')(inputs)
    x = MaxPooling1D(2, strides=2)(x)
    x = Conv1D(128, 11, activation=activation, padding='same')(x)
    x = MaxPooling1D(2, strides=2)(x)
    x = Conv1D(256, 11, activation=activation, padding='same')(x)
    x = MaxPooling1D(2, strides=2)(x)
    x = Conv1D(512, 11, activation=activation, padding='same')(x)
    x = MaxPooling1D(2, strides=2)(x)
    x = Conv1D(512, 11, activation=activation, padding='same')(x)
    x = MaxPooling1D(2, strides=2)(x)
    x = Flatten()(x)
    x = Dense(512, activation=activation)(x)
    x = Dense(256, activation=activation)(x)
    model = Model(inputs, x)
    model.summary()
    return model


@neuralnetwork
def DLNW_CNN2(input_dim, activation):
    model = Sequential()
    model.add(Input(shape=(input_dim, 1)))
    model.add(Conv1D(64, 11, strides=2, activation=activation))
    model.add(AveragePooling1D(2, strides=2))
    model.add(Conv1D(128, 11, activation=activation, padding='same'))
    model.add(AveragePooling1D(2, strides=2))
    model.add(Conv1D(256, 11, activation=activation, padding='same'))
    model.add(AveragePooling1D(2, strides=2))
    model.add(Conv1D(512, 11, activation=activation, padding='same'))
    model.add(AveragePooling1D(2, strides=2))
    model.add(Conv1D(512, 11, activation=activation, padding='same'))
    model.add(AveragePooling1D(2, strides=2))
    model.add(Flatten())
    model.add(Dense(4096, activation=activation))
    model.add(Dense(4096, activation=activation))
    return model


class identity_block(Layer):
    def __init__(self, filters, kernel_size, strides=1, activation="relu", padding="same"):
        self.activation = activation
        self.layer_Conv1D_1 = Conv1D(filters, kernel_size, strides, padding, activation=activation)
        self.layer_Conv1D_2 = Conv1D(filters, kernel_size, strides, padding, activation=activation)
        self.layer_BN_1 = BatchNormalization(axis=1)
        self.layer_BN_2 = BatchNormalization(axis=1)
        super().__init__()

    def call(self, inputs, *args, **kwargs):
        x = self.layer_Conv1D_1(inputs)
        x = self.layer_BN_1(x)
        x = self.layer_Conv1D_2(x)
        x = self.layer_BN_2(x)
        x = Add()([x, inputs])
        x = Activation(self.activation)(x)
        return x


class convolution_block(Layer):
    def __init__(self, filters, kernel_size, strides=1, activation="relu", padding="same"):
        self.activation = activation
        self.layer_Conv1D_1 = Conv1D(filters, kernel_size, strides, padding, activation=activation)
        self.layer_Conv1D_2 = Conv1D(filters, kernel_size, strides, padding, activation=activation)
        self.layer_Conv1D_3 = Conv1D(filters, kernel_size, strides, padding, activation=activation)
        self.layer_BN_1 = BatchNormalization(axis=1)
        self.layer_BN_2 = BatchNormalization(axis=1)
        self.layer_BN_3 = BatchNormalization(axis=1)
        super().__init__()

    def call(self, inputs, *args, **kwargs):
        x = self.layer_Conv1D_1(inputs)
        x = self.layer_BN_1(x)
        x = self.layer_Conv1D_2(x)
        x = self.layer_BN_2(x)
        x_short = self.layer_Conv1D_3(inputs)
        x_short = self.layer_BN_3(x_short)
        x = Add()([x, x_short])
        x = Activation(self.activation)(x)
        return x


@neuralnetwork
def DLNW_RESNET(input_dim, activation):
    kernel_size = 9
    model = Sequential()
    model.add(Input(shape=(input_dim, 1)))
    model.add(Conv1D(64, kernel_size, activation=activation, padding='same'))
    # model.add(AveragePooling1D(2, 2))
    model.add(convolution_block(64, kernel_size, activation=activation))
    model.add(identity_block(64, kernel_size, activation=activation))
    # model.add(AveragePooling1D(2, 2))
    model.add(convolution_block(128, kernel_size, activation=activation))
    model.add(identity_block(128, kernel_size, activation=activation))
    # model.add(AveragePooling1D(2, 2))
    model.add(convolution_block(256, kernel_size, activation=activation))
    model.add(identity_block(256, kernel_size, activation=activation))
    # model.add(AveragePooling1D(2, 2))
    model.add(convolution_block(512, kernel_size, activation=activation))
    model.add(identity_block(512, kernel_size, activation=activation))
    # model.add(AveragePooling1D(2, 2))
    model.add(Flatten())
    model.add(Dense(4096, activation=activation))
    model.add(Dense(4096, activation=activation))
    return model


@neuralnetwork
def DLNW_CNNMGU(input_dim, activation):
    model = Sequential()
    model.add(Input(shape=(input_dim, 1)))
    model.add(Conv1D(4, 10, activation=activation, padding='same'))
    model.add(BatchNormalization(momentum=0.9))
    # model.add(AveragePooling1D(2, strides=2))
    model.add(Flatten())
    model.add(Reshape((1, -1)))
    model.add(GRU(256, return_sequences=False))
    model.add(Dropout(0.5))
    return model


@neuralnetwork
def DLNW_LSTM(input_dim, activation):
    model = Sequential()
    model.add(Input(shape=(input_dim, 1)))
    model.add(Reshape((1, -1)))
    model.add(LSTM(256, return_sequences=False, activation=activation))
    model.add(Dense(512, activation=activation))
    return model


@neuralnetwork
def DLNW_CNNLSTM(input_dim, activation):
    model = Sequential()
    model.add(Input(shape=(input_dim, 1)))
    model.add(Conv1D(4, 50, activation=activation, padding='same'))
    model.add(BatchNormalization(momentum=0.9))
    # model.add(AveragePooling1D(2, strides=2))
    model.add(Reshape((1, -1)))
    model.add(LSTM(128, return_sequences=False, activation=activation))
    model.add(BatchNormalization(momentum=0.9))
    model.add(Dropout(0.5))
    return model


class TransformerEncoder(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = Dense(32, activation='softmax')
        self.dense2 = Dense(64, activation='relu')
        self.layernorm = LayerNormalization()

    def call(self, inputs, *args, **kwargs):
        attention_probs = self.dense1(inputs)
        x = Reshape((-1, 1))(inputs)
        y = Reshape((1, -1))(attention_probs)
        attention_mul = Multiply()([x, y])
        mlp = self.dense2(attention_mul)
        return self.layernorm(mlp)


# class PositionalEmbedding(Layer):
#     def __init__(self, sequence_length, input_dim, output_dim, **kwargs):
#         super().__init__(**kwargs)
#         self.token_embeddings = Embedding(input_dim=input_dim, output_dim=output_dim)
#         self.position_embeddings = Embedding(input_dim=sequence_length, output_dim=output_dim)
#         self.sequence_length = sequence_length
#         self.input_dim = input_dim
#         self.output_dim = output_dim
#
#     def call(self, inputs, *args, **kwargs):
#         length = tf.shape(inputs)[-1]
#         positions = tf.range(start=0, limit=length, delta=1)
#         embedded_tokens = self.token_embeddings(inputs)
#         embedded_positions = self.position_embeddings(positions)
#         return embedded_tokens + embedded_positions
#
#     def compute_mask(self, inputs, mask=None):
#         return tf.math.not_equal(inputs, 0)
#
#     def get_config(self):
#         config = super().get_config()
#         config.update({
#             "output_dim": self.output_dim,
#             "sequence_length": self.sequence_length,
#             "input_dim": self.input_dim, })
#         return config

@neuralnetwork
def DLNW_Transformer(input_dim, activation):
    model = Sequential()
    model.add(Input(shape=(input_dim, 1)))
    model.add(Conv1D(4, 50, activation=activation, padding='same'))
    model.add(BatchNormalization(momentum=0.9))
    model.add(AveragePooling1D(2, strides=2))
    model.add(Reshape((1, -1)))
    model.add(Flatten())
    # model.add(PositionalEmbedding(sequence_length=input_dim, input_dim=1000, output_dim=32))
    model.add(TransformerEncoder())
    model.add(Reshape((-1, 32)))
    model.add(GlobalMaxPooling1D())
    model.add(Dense(256, activation=activation))
    model.add(Dropout(0.5))
    model.summary()
    return model


custom_comp = {'identity_block': identity_block, 'convolution_block': convolution_block, 'TransformerEncoder': TransformerEncoder}

NETWORK = {
    'MLP1': DLNW_MLP1,
    'MLP2': DLNW_MLP2,
    'CNN1': DLNW_CNN1,
    'CNN2': DLNW_CNN2,
    'RESNET': DLNW_RESNET,
    'CNNMGU': DLNW_CNNMGU,
    'LSTM': DLNW_LSTM,
    'CNNLSTM': DLNW_CNNLSTM,
    'Self-Attention': DLNW_Transformer
}
