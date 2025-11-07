import numpy as np
import os
from keras.callbacks import Callback
from keras.utils import to_categorical
from keras.models import load_model
from attacker.network import NETWORK
from tqdm import tqdm


class DLSCACallback(Callback):
    def __init__(self, attacker):
        self.attacker = attacker
        super().__init__()

    def on_epoch_end(self, epoch, logs=None):
        self.attacker.accuracy.append(logs['accuracy'])
        self.attacker.loss.append(logs['loss'])
        if 'val_loss' in logs:
            self.attacker.val_loss.append(logs['val_loss'])
            self.attacker.val_accuracy.append(logs['val_accuracy'])

    def on_batch_end(self, batch, logs=None):
        if self.attacker.stop_train:
            self.model.stop_training = True


class ProbCalculator():
    def __init__(self):
        self.guess_key_likelihood = np.zeros((256))

    def update(self, models, traces_attack_list, midvalue_list):
        """统一更新方法，处理单个或多个模型"""
        for n, model in enumerate(models):
            # 准备输入数据
            if isinstance(model.get_layer(index=0).input_shape, list):
                input_layer_shape = model.get_layer(index=0).input_shape[0]
            else:
                input_layer_shape = model.get_layer(index=0).input_shape

            traces_reshape = traces_attack_list[n]
            if len(input_layer_shape) == 3:
                traces_reshape = traces_attack_list[n].reshape(
                    (traces_attack_list[n].shape[0], traces_attack_list[n].shape[1], 1))

            # 模型预测
            predict_matrix = model.predict(traces_reshape, verbose=0)

            # 计算似然度
            midvalue = midvalue_list[n]
            if len(midvalue.shape) == 2:
                likelihood_matrix = np.array(
                    [predict_matrix[i, midvalue[i]] for i in range(predict_matrix.shape[0])])
            else:
                likelihood_matrix = np.prod(
                    2 * predict_matrix[:, None, :] * midvalue - predict_matrix[:, None, :] - midvalue + 1, axis=2)

            # 避免对数为0或负数
            min_nzero = min(likelihood_matrix[likelihood_matrix != 0])
            likelihood_matrix = np.where(likelihood_matrix == 0, min_nzero, likelihood_matrix)

            guess_key_likelihood = np.sum(np.log(likelihood_matrix), axis=0)
            self.guess_key_likelihood = self.guess_key_likelihood + guess_key_likelihood

    def get_prob(self):
        """获取概率分布"""
        likelihood = self.guess_key_likelihood.copy()
        return likelihood

    def reset(self):
        """重置似然度"""
        self.guess_key_likelihood = np.zeros((256))


class Attacker():
    def __init__(self, epochs, batch_size, learning_rate, activation="relu", validation_split=0):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.activation = activation
        self.verbose = 1
        self.validation_split = validation_split
        self.accuracy = []
        self.loss = []
        self.val_loss = []
        self.val_accuracy = []
        self.stop_train = False
        # 统一使用模型列表
        self.models = []
        self.prob_calculator = ProbCalculator()

    def get_output_class(self, profile_label):
        if len(profile_label.shape) == 2:
            self.output_class = profile_label.shape[1]
        else:
            max_mv = np.max(profile_label)
            if max_mv > 100:
                self.output_class = 256
            elif max_mv > 2:
                self.output_class = 9
            else:
                self.output_class = 2

    def load_models(self, model_paths):
        """加载模型，支持单个路径或多个路径"""
        if not isinstance(model_paths, list):
            model_paths = [model_paths]

        self.models = []
        for model_path in model_paths:
            assert os.path.exists(model_path), f"Model path {model_path} is not exists!"
            self.models.append(load_model(model_path))

    def profile(self, profile_traces, profile_label, model_path, network="MLP1", load_new_network=True):
        self.profile_traces = profile_traces
        self.profile_label = profile_label
        self.get_output_class(profile_label)
        if load_new_network:
            model_func = NETWORK[network]
            self.model = model_func(self)
        else:
            assert os.path.exists(model_path), "Model path is not exists!"
            self.model = load_model(model_path)
        train_model_callback = DLSCACallback(self)
        if isinstance(self.model.get_layer(index=0).input_shape, list):
            input_layer_shape = self.model.get_layer(index=0).input_shape[0]
        else:
            input_layer_shape = self.model.get_layer(index=0).input_shape
        train_traces_reshape = profile_traces
        if len(input_layer_shape) == 3:
            train_traces_reshape = profile_traces.reshape((profile_traces.shape[0], profile_traces.shape[1], 1))
        train_labels = profile_label
        if len(profile_label.shape) == 1:
            train_labels = to_categorical(profile_label, num_classes=self.output_class)
        self.model.fit(x=train_traces_reshape, y=train_labels, batch_size=self.batch_size, verbose=self.verbose,
                       epochs=self.epochs, callbacks=[train_model_callback], validation_split=self.validation_split)
        self.model.save(filepath=model_path, overwrite=True, include_optimizer=True)

    def __update__(self, attack_traces_list, attack_midvalue_list):
        """统一的更新方法"""
        self.prob_calculator.update(self.models, attack_traces_list, attack_midvalue_list)

    def attack(self, attack_traces_list, attack_midvalue_list, real_key=None):
        """统一的攻击方法"""
        assert len(attack_traces_list) == len(self.models), "Number of trace datasets must match number of models"
        assert len(attack_midvalue_list) == len(self.models), "Number of midvalue datasets must match number of models"

        self.__update__(attack_traces_list, attack_midvalue_list)

        likelihood = self.prob_calculator.get_prob()
        guess_key = np.argmax(likelihood)
        if real_key is None:
            self.prob_calculator.reset()
            return guess_key, likelihood

        prob_sort = np.argsort(np.argsort(-likelihood))
        key_rank = prob_sort[real_key]
        self.prob_calculator.reset()
        return key_rank, guess_key, -likelihood

    def attack_steps(self, attack_traces_list, attack_midvalue_list, attack_steps, real_key=None):
        """分步攻击方法"""
        assert len(attack_traces_list) == len(self.models), "Number of trace datasets must match number of models"
        assert len(attack_midvalue_list) == len(self.models), "Number of midvalue datasets must match number of models"

        # 找到最小的轨迹数作为基准
        trs_num = min([traces.shape[0] for traces in attack_traces_list])
        index = [i for i in range(0, trs_num, attack_steps)]
        index.append(trs_num)

        for i in range(len(index) - 1):
            # 获取当前批次的每个模型的数据
            traces_batch = [traces[index[i]:index[i + 1]] for traces in attack_traces_list]
            midvalue_batch = [midvalue[index[i]:index[i + 1]] for midvalue in attack_midvalue_list]

            self.__update__(traces_batch, midvalue_batch)

            likelihood = self.prob_calculator.get_prob()
            guess_key = np.argmax(likelihood)
            if real_key is None:
                yield guess_key, likelihood, index[i + 1]
                continue
            prob_sort = np.argsort(np.argsort(-likelihood))
            key_rank = prob_sort[real_key]
            yield key_rank, guess_key, -likelihood, index[i + 1]

        self.prob_calculator.reset()


    def get_accuracy(self, traces, midvalue, model_index=0):
        """计算准确率，使用指定模型"""
        if len(self.models) == 0:
            raise ValueError("No models loaded")

        if model_index >= len(self.models):
            raise ValueError(f"Model index {model_index} out of range, only {len(self.models)} models available")

        model_to_use = self.models[model_index]

        if isinstance(model_to_use.get_layer(index=0).input_shape, list):
            input_layer_shape = model_to_use.get_layer(index=0).input_shape[0]
        else:
            input_layer_shape = model_to_use.get_layer(index=0).input_shape

        attack_traces_reshape = traces
        if len(input_layer_shape) == 3:
            attack_traces_reshape = traces.reshape((traces.shape[0], traces.shape[1], 1))

        predict_matrix = model_to_use.predict(attack_traces_reshape, verbose=0)
        if len(midvalue.shape) == 1:
            predict_midvlue = np.argmax(predict_matrix, axis=1)
        else:
            vec = 2 ** np.arange(midvalue.shape[1])[::-1]
            midvalue = midvalue @ vec
            predict_midvlue = predict_matrix.round() @ vec
        accuracy = ((midvalue == predict_midvlue).sum()) / traces.shape[0]
        return accuracy