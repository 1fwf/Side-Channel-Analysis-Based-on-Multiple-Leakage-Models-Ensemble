import os
from utils.file_loader import load_trs_to_dict
from utils.file_loader import save_dict_to_hdf5
from utils.file_loader import load_hdf5_to_dict
from utils.data_manager import DataManager
from attacker import DLSCA
from attacker.network import NETWORK


def prepare_data_software(leakage_model='sbox_in'):
    target_byte = 0
    midvalue_name = leakage_model
    trsfile_path = '../dataset/AES_MASK_OSR_60000+Trim.trs'
    trs_dict = load_trs_to_dict(trsfile_path)

    traces = trs_dict['TRACES']
    # 使用正确的键名 'Plaintext'
    plaintext = trs_dict['PARAM']['Plaintext']
    main_key = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10]
    data_manager = DataManager(traces, plaintext, main_key=main_key, midvalue_name=midvalue_name,
                               target_byte=target_byte)
    profile_index_start = 0
    profile_index_end = 50000
    profile_dataset = data_manager.get_profile_dataset(profile_index_start, profile_index_end)
    attack_index_start = 50000
    attack_index_end = 60000
    attack_dataset = data_manager.get_attack_dataset(attack_index_start, attack_index_end)
    return profile_dataset, attack_dataset


# def prepare_data_hardware(leakage_model='round10_xor'):
#     target_byte = 0
#     midvalue_name = leakage_model
#     trsfile_path = '../dataset/AES_POWER_CW305_NO-PROTECT_60000.trs'
#     trs_dict = load_trs_to_dict(trsfile_path)
#
#     traces = trs_dict['TRACES']
#     # 硬件实现可能使用 'Ciphertext' 而不是 'ciphertext'
#     if 'Ciphertext' in trs_dict['PARAM']:
#         ciphertext = trs_dict['PARAM']['Ciphertext']
#     elif 'ciphertext' in trs_dict['PARAM']:
#         ciphertext = trs_dict['PARAM']['ciphertext']
#     else:
#         print("Available parameter keys:", list(trs_dict['PARAM'].keys()))
#         raise KeyError("Could not find ciphertext parameter in TRS file")
#
#     main_key = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10]
#     data_manager = DataManager(traces, ciphertext=ciphertext, main_key=main_key, midvalue_name=midvalue_name,
#                                target_byte=target_byte)
#     profile_index_start = 0
#     profile_index_end = 50000
#     profile_dataset = data_manager.get_profile_dataset(profile_index_start, profile_index_end)
#     attack_index_start = 50000
#     attack_index_end = 60000
#     attack_dataset = data_manager.get_attack_dataset(attack_index_start, attack_index_end)
#     return profile_dataset, attack_dataset


def profile(profile_traces, profile_label, model_path, attacker, network='CNN1', gen_new_model=True):
    assert network in NETWORK, f"The network must choose in {NETWORK}!"
    load_new_network = gen_new_model or not os.path.exists(model_path)
    attacker.profile(profile_traces, profile_label, model_path, network, load_new_network)


def test_DLSCA_steps(attack_datasets, attacker):
    attack_steps = 100
    max_trs_num = 10000

    if not isinstance(attack_datasets, list):
        attack_datasets = [attack_datasets]

    # 提取所有数据集的轨迹和中间值
    traces_list = [dataset['traces'] for dataset in attack_datasets]
    midvalue_list = [dataset['midvalue'] for dataset in attack_datasets]

    # 使用第一个数据集的真实密钥
    real_key = attack_datasets[0]['round_key'] if 'round_key' in attack_datasets[0] else None

    attack_gen = attacker.attack_steps(traces_list, midvalue_list, attack_steps, real_key)
    try:
        while True:
            key_rank, guess_key, _, index = next(attack_gen)
            print(f"traces_num:{index} key_rank:{key_rank} guess_key:{guess_key}")
            if index >= max_trs_num:
                raise StopIteration
    except StopIteration:
        info = "attack success." if key_rank == 0 else "attack fail!"
        print(info)

def test_DLSCA_AC(profile_traces, profile_label, attacker):
    accuracy = attacker.get_accuracy(profile_traces, profile_label)
    print(f"accuracy: {accuracy}")


def test_models(model_paths, attack_dataset_paths, profile_dataset_paths=None,
                epochs=200, batch_size=200, learning_rate=0.00001):
    """
    统一的模型测试函数

    参数:
    - model_paths: 模型路径列表，单个或多个
    - attack_dataset_paths: 攻击数据集路径列表，与模型一一对应
    - profile_dataset_paths: 建模数据集路径列表（可选，用于准确率测试）
    - epochs, batch_size, learning_rate: 攻击器参数
    """
    if not isinstance(model_paths, list):
        model_paths = [model_paths]
    if not isinstance(attack_dataset_paths, list):
        attack_dataset_paths = [attack_dataset_paths]

    # 检查模型和数据集数量匹配
    assert len(model_paths) == len(attack_dataset_paths), \
        "模型数量必须与攻击数据集数量相同"

    # 创建攻击器
    attacker = DLSCA.Attacker(epochs, batch_size, learning_rate)

    # 加载模型
    attacker.load_models(model_paths)

    # 加载攻击数据集
    attack_datasets = [load_hdf5_to_dict(path) for path in attack_dataset_paths]

    # 测试逐步攻击
    print("Step-by-step attack:")
    test_DLSCA_steps(attack_datasets, attacker)

    # 如果提供了建模数据集，测试准确率
    if profile_dataset_paths:
        if not isinstance(profile_dataset_paths, list):
            profile_dataset_paths = [profile_dataset_paths]

        assert len(model_paths) == len(profile_dataset_paths), \
            "模型数量必须与建模数据集数量相同"

        for i, path in enumerate(profile_dataset_paths):
            profile_dataset = load_hdf5_to_dict(path)
            profile_traces = profile_dataset['traces']
            profile_label = profile_dataset['midvalue']
            print(f"Accuracy test for model {i}:")
            test_DLSCA_AC(profile_traces, profile_label, attacker)


def run_single_experiment(data_prepare_function, network_model, leakage_model, implementation_type,
                          model_save_directory, profile_dataset_save_directory, attack_dataset_save_directory):
    """
    运行单个实验：准备数据、训练模型、保存结果

    参数:
    - data_prepare_function: 数据准备函数
    - network_model: 网络模型名称
    - leakage_model: 泄露模型名称
    - implementation_type: 实现类型（software/hardware）
    - model_save_directory: 模型保存目录
    - profile_dataset_save_directory: 建模数据集保存目录
    - attack_dataset_save_directory: 攻击数据集保存目录
    """
    # 创建保存目录
    os.makedirs(model_save_directory, exist_ok=True)
    os.makedirs(profile_dataset_save_directory, exist_ok=True)
    os.makedirs(attack_dataset_save_directory, exist_ok=True)

    # 准备数据
    profile_dataset, attack_dataset = data_prepare_function(leakage_model)

    # 生成文件名（使用网络模型和泄露模型）
    base_filename = f"{implementation_type}_{network_model}_{leakage_model}"

    # 保存数据集
    profile_save_path = os.path.join(profile_dataset_save_directory, f'{base_filename}_profile.h5')
    attack_save_path = os.path.join(attack_dataset_save_directory, f'{base_filename}_attack.h5')

    save_dict_to_hdf5(profile_dataset, profile_save_path)
    save_dict_to_hdf5(attack_dataset, attack_save_path)

    # 训练模型
    model_path = os.path.join(model_save_directory, f'{base_filename}_model.h5')
    epochs = 200
    batch_size = 200
    learning_rate = 0.00001
    attacker = DLSCA.Attacker(epochs, batch_size, learning_rate)

    profile_traces = profile_dataset['traces']
    profile_label = profile_dataset['midvalue']
    profile(profile_traces, profile_label, model_path, attacker, network_model)

    print(f"Experiment completed:")
    print(f"  Implementation: {implementation_type}")
    print(f"  Network model: {network_model}")
    print(f"  Leakage model: {leakage_model}")
    print(f"  Model saved: {model_path}")
    print(f"  Profile dataset saved: {profile_save_path}")
    print(f"  Attack dataset saved: {attack_save_path}")

    return model_path, profile_save_path, attack_save_path


def main():
    # 配置参数
    model_save_directory = '../saved_models'
    profile_dataset_save_directory = '../saved_datasets/profile'
    attack_dataset_save_directory = '../saved_datasets/attack'
    epochs = 200
    batch_size = 200
    learning_rate = 0.00001

    # 选择运行模式
    # True: 直接测试已有模型
    # False: 训练新模型并测试
    DIRECT_TEST_MODE = True  # 修改这个变量来切换模式

    if not DIRECT_TEST_MODE:
        # 训练新模型并测试

        # 定义实验配置
        experiments = [
            {
                'data_prepare_function': prepare_data_software,
                'network_model': 'CNN1',
                'leakage_model': 'sbox_out',
                'implementation_type': 'software'
            },
            {
                'data_prepare_function': prepare_data_software,
                'network_model': 'CNN1',
                'leakage_model': 'sbox_in',
                'implementation_type': 'software'
            },
            {
                'data_prepare_function': prepare_data_software,
                'network_model': 'CNN1',
                'leakage_model': 'sbox_in_hw',
                'implementation_type': 'software'
            },
            {
                'data_prepare_function': prepare_data_software,
                'network_model': 'CNN1',
                'leakage_model': 'sbox_out_hw',
                'implementation_type': 'software'
            },
            # 可以添加更多实验配置
        ]

        # 存储所有实验的结果
        experiment_results = []

        # 运行所有实验
        for experiment in experiments:
            print(
                f"\nRunning experiment: {experiment['implementation_type']} - {experiment['network_model']} - {experiment['leakage_model']}")

            model_path, profile_path, attack_path = run_single_experiment(
                data_prepare_function=experiment['data_prepare_function'],
                network_model=experiment['network_model'],
                leakage_model=experiment['leakage_model'],
                implementation_type=experiment['implementation_type'],
                model_save_directory=model_save_directory,
                profile_dataset_save_directory=profile_dataset_save_directory,
                attack_dataset_save_directory=attack_dataset_save_directory
            )

            experiment_results.append({
                'implementation_type': experiment['implementation_type'],
                'network_model': experiment['network_model'],
                'leakage_model': experiment['leakage_model'],
                'model_path': model_path,
                'profile_path': profile_path,
                'attack_path': attack_path
            })

        # 测试所有新训练的模型
        print("\n=== 测试所有新训练的模型 ===")

        # 测试单个模型
        for result in experiment_results:
            print(
                f"\n--- 测试单个模型: {result['implementation_type']} - {result['network_model']} - {result['leakage_model']} ---")
            test_models(
                model_paths=result['model_path'],
                attack_dataset_paths=result['attack_path'],
                profile_dataset_paths=result['profile_path'],
                epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
            )

        # # 测试所有模型的集成
        # print("\n=== 测试所有模型的集成 ===")
        # model_paths = [result['model_path'] for result in experiment_results]
        # attack_dataset_paths = [result['attack_path'] for result in experiment_results]
        # profile_dataset_paths = [result['profile_path'] for result in experiment_results]
        #
        # test_models(
        #     model_paths=model_paths,
        #     attack_dataset_paths=attack_dataset_paths,
        #     profile_dataset_paths=profile_dataset_paths,
        #     epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
        # )

    else:
        print("=== 直接测试已有模型 ===")

        # 单个模型测试
        # print("\n--- 单个模型测试 ---")
        # test_models(
        #     model_paths=[
        #         '../saved_models/software_MLP1_sbox_out_model.h5',
        #
        #     ],
        #     attack_dataset_paths=[
        #         '../saved_datasets/attack/software_MLP1_sbox_out_attack.h5',
        #
        #     ],
        #     epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
        # )

        # 多个模型集成测试
        print("\n--- 多个模型集成测试 ---")
        test_models(
            model_paths=[
                'D:/上传/sca_scripts/saved_models/software_CNN1_sbox_out_model.h5',
                'D:/上传/sca_scripts/saved_models/software_CNN1_sbox_in_model.h5',
                # 添加更多模型路径...
            ],
            attack_dataset_paths=[
                'D:/上传/sca_scripts/saved_datasets/attack/software_CNN1_sbox_out_attack.h5',
                'D:/上传/sca_scripts/saved_datasets/attack/software_CNN1_sbox_in_attack.h5',
                # 添加更多对应的攻击数据集路径...
            ],
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
        )


if __name__ == '__main__':
    main()