import os

import numpy as np

from utils.file_loader import load_trs_to_dict
from utils.file_loader import save_dict_to_hdf5
from utils.file_loader import load_hdf5_to_dict
from utils.data_manager import DataManager
from attacker import DLSCA
from attacker.network import NETWORK


def prepare_data_software(leakage_model):
    target_byte = 0
    midvalue_name = leakage_model
    trsfile_path = '../dataset/AES_MASK_OSR_60000+Trim2.trs'
    trs_dict = load_trs_to_dict(trsfile_path)

    traces = trs_dict['TRACES']
    # Use correct key name 'Plaintext'
    plaintext = trs_dict['PARAM']['Plaintext']
    main_key = [0x01, 0x23, 0xE0, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10]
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
#     # Hardware implementation may use 'Ciphertext' instead of 'ciphertext'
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

    # Extract traces and midvalues from all datasets
    for dataset in attack_datasets:
        shuffle_indices = np.random.permutation(dataset['traces'].shape[0])
        dataset['traces']=dataset['traces'][shuffle_indices]
        dataset['midvalue']=dataset['midvalue'][shuffle_indices]

    traces_list = [dataset['traces'] for dataset in attack_datasets]
    midvalue_list = [dataset['midvalue'] for dataset in attack_datasets]

    # Use real key from first dataset
    real_key = 0x01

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
                epochs=600, batch_size=200, learning_rate=0.00001):
    """
    Unified model testing function

    Parameters:
    - model_paths: list of model paths, single or multiple
    - attack_dataset_paths: list of attack dataset paths, corresponding to models one by one
    - profile_dataset_paths: list of profiling dataset paths (optional, for accuracy testing)
    - epochs, batch_size, learning_rate: attacker parameters
    """
    if not isinstance(model_paths, list):
        model_paths = [model_paths]
    if not isinstance(attack_dataset_paths, list):
        attack_dataset_paths = [attack_dataset_paths]

    # Check if number of models matches number of attack datasets
    assert len(model_paths) == len(attack_dataset_paths), \
        "Number of models must match number of attack datasets"

    # Create attacker
    attacker = DLSCA.Attacker(epochs, batch_size, learning_rate)

    # Load models
    attacker.load_models(model_paths)

    # Load attack datasets
    attack_datasets = [load_hdf5_to_dict(path) for path in attack_dataset_paths]

    # Test step-by-step attack
    print("Step-by-step attack:")
    test_DLSCA_steps(attack_datasets, attacker)

    # Test accuracy if profiling datasets are provided
    if profile_dataset_paths:
        if not isinstance(profile_dataset_paths, list):
            profile_dataset_paths = [profile_dataset_paths]

        assert len(model_paths) == len(profile_dataset_paths), \
            "Number of models must match number of profiling datasets"

        for i, path in enumerate(profile_dataset_paths):
            profile_dataset = load_hdf5_to_dict(path)
            profile_traces = profile_dataset['traces']
            profile_label = profile_dataset['midvalue']
            print(f"Accuracy test for model {i}:")
            test_DLSCA_AC(profile_traces, profile_label, attacker)


def run_single_experiment(data_prepare_function, network_model, leakage_model, implementation_type,
                          model_save_directory, profile_dataset_save_directory, attack_dataset_save_directory):
    """
    Run single experiment: prepare data, train model, save results

    Parameters:
    - data_prepare_function: data preparation function
    - network_model: network model name
    - leakage_model: leakage model name
    - implementation_type: implementation type (software/hardware)
    - model_save_directory: model save directory
    - profile_dataset_save_directory: profiling dataset save directory
    - attack_dataset_save_directory: attack dataset save directory
    """
    # Create save directories
    os.makedirs(model_save_directory, exist_ok=True)
    os.makedirs(profile_dataset_save_directory, exist_ok=True)
    os.makedirs(attack_dataset_save_directory, exist_ok=True)

    # Prepare data
    profile_dataset, attack_dataset = data_prepare_function(leakage_model)

    # Generate filenames (using network model and leakage model)
    base_filename = f"{implementation_type}_{network_model}_{leakage_model}"

    # Save datasets
    profile_save_path = os.path.join(profile_dataset_save_directory, f'{base_filename}_profile.h5')
    attack_save_path = os.path.join(attack_dataset_save_directory, f'{base_filename}_attack.h5')

    save_dict_to_hdf5(profile_dataset, profile_save_path)
    save_dict_to_hdf5(attack_dataset, attack_save_path)

    # Train model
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
    # Configuration parameters
    model_save_directory = '../saved_models'
    profile_dataset_save_directory = '../saved_datasets/profile'
    attack_dataset_save_directory = '../saved_datasets/attack'
    epochs = 200
    batch_size = 200
    learning_rate = 0.00001

    # Select run mode
    # True: directly test existing models
    # False: train new models and test
    DIRECT_TEST_MODE = True  # Change this variable to switch modes

    if not DIRECT_TEST_MODE:
        # Train new models and test

        # Define experiment configurations
        experiments = [
            {
                'data_prepare_function': prepare_data_software,
                'network_model': 'CNN1',
                'leakage_model': 'sbox_in_hw',
                'implementation_type': 'software'
            },
            # {
            #     'data_prepare_function': prepare_data_software,
            #     'network_model': 'MLP1',
            #     'leakage_model': 'sbox_in',
            #     'implementation_type': 'software'
            # },
            # {
            #     'data_prepare_function': prepare_data_software,
            #     'network_model': 'MLP1',
            #     'leakage_model': 'sbox_in_hw',
            #     'implementation_type': 'software'
            # },
            # {
            #     'data_prepare_function': prepare_data_software,
            #     'network_model': 'MLP1',
            #     'leakage_model': 'sbox_out_hw',
            #     'implementation_type': 'software'
            # },

            # Can add more experiment configurations
        ]

        # Store results of all experiments
        experiment_results = []

        # Run all experiments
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

        # Test all newly trained models
        print("\n=== Testing All Newly Trained Models ===")

        # Test single models
        for result in experiment_results:
            print(
                f"\n--- Testing Single Model: {result['implementation_type']} - {result['network_model']} - {result['leakage_model']} ---")
            test_models(
                model_paths=result['model_path'],
                attack_dataset_paths=result['attack_path'],
                profile_dataset_paths=result['profile_path'],
                epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
            )

    else:
        print("=== Directly Testing Existing Models ===")

        # Multiple model ensemble testing
        print("\n--- Multiple Model Ensemble Testing ---")
        test_models(
            model_paths=[
                '../saved_models/software_MLP1_sbox_in_model.h5',
                # '../saved_models/software_MLP1_sbox_out_model.h5',
                # '../saved_models/software_MLP1_sbox_in_hw_model.h5',
                '../saved_models/software_MLP1_sbox_out_hw_model.h5',
                # Add more model paths...
            ],
            attack_dataset_paths=[
                '../saved_datasets/attack/software_MLP1_sbox_in_attack.h5',
                # '../saved_datasets/attack/software_MLP1_sbox_out_attack.h5',
                # '../saved_datasets/attack/software_MLP1_sbox_in_hw_attack.h5',
                '../saved_datasets/attack/software_MLP1_sbox_out_hw_attack.h5',
                # Add more corresponding attack dataset paths...
            ],
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
        )


if __name__ == '__main__':
    main()
