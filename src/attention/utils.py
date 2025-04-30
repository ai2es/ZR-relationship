import os 

def get_next_experiment_number(filepath='file.txt'):
    """Reads, increments, and updates the experiment number."""
    try:
        if not os.path.exists(filepath):
            with open(filepath, 'w') as f:
                f.write('1')
            return 1

        with open(filepath, 'r+') as f:
            content = f.read().strip()
            experiment_number = int(content) if content else 0
            experiment_number += 1
            f.seek(0)
            f.write(str(experiment_number))
            f.truncate()
            f.close() 
        return experiment_number

    except Exception as e:
        raise RuntimeError(f"Failed to get or update experiment number: {e}")