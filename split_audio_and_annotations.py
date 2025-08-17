import os
import re
import sys
from pydub import AudioSegment
from datetime import datetime, timedelta

def timestamp_to_milliseconds(timestamp):
    """
    Convert timestamp string to milliseconds.
    
    Args:
        timestamp (str): Timestamp in format "HH:MM:SS.mmm"
    
    Returns:
        int: Total milliseconds
    """
    try:
        t = datetime.strptime(timestamp, "%H:%M:%S.%f")
        delta = timedelta(hours=t.hour, minutes=t.minute, seconds=t.second, microseconds=t.microsecond)
        return int(delta.total_seconds() * 1000)
    except ValueError:
        # Fallback for different timestamp formats
        parts = timestamp.split('.')
        base_time = datetime.strptime(parts[0], "%H:%M:%S")
        microseconds = int(parts[1]) if len(parts) > 1 else 0
        delta = timedelta(hours=base_time.hour, minutes=base_time.minute, 
                          seconds=base_time.second, microseconds=microseconds)
        return int(delta.total_seconds() * 1000)

def milliseconds_to_timestamp(milliseconds):
    """
    Convert milliseconds to timestamp string.
    
    Args:
        milliseconds (int): Total milliseconds
    
    Returns:
        str: Timestamp in format "HH:MM:SS.mmm"
    """
    # Convert milliseconds to timedelta
    total_seconds = milliseconds / 1000
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    # Separate whole seconds and milliseconds
    whole_seconds = int(seconds)
    ms = int((seconds - whole_seconds) * 1000)
    
    # Format the timestamp
    return f"{int(hours):02d}:{int(minutes):02d}:{whole_seconds:02d}.{ms:03d}"

def calculate_sd_duration(start_time, end_time):
    """
    Calculate speech duration between start and end timestamps.
    
    Args:
        start_time (str): Start timestamp
        end_time (str): End timestamp
    
    Returns:
        float: Duration in seconds
    """
    start_ms = timestamp_to_milliseconds(start_time)
    end_ms = timestamp_to_milliseconds(end_time)
    duration_seconds = (end_ms - start_ms) / 1000.0
    return round(duration_seconds, 2)

def process_annotations(input_file, output_file=None, recalculate_sd=True):
    """
    Process and renumber speakers in an annotation file without modifying other content.
    Also recalculates SD values based on timestamps.
    
    Args:
        input_file (str): Path to input annotation file
        output_file (str, optional): Path to output annotation file. If None, 
                                     will use the same name as input_file.
        recalculate_sd (bool, optional): Whether to recalculate SD values. Defaults to True.
    """
    # If output_file is not specified, use the same name as input_file
    if output_file is None:
        output_file = input_file
    
    # Read original content without automatic line conversion
    with open(input_file, 'r', encoding='utf-8', newline='') as f:
        original_content = f.read()
    
    # Find all unique speaker numbers
    speaker_pattern = re.compile(r'default\s+speaker(\d+)')
    all_speakers = sorted(set(
        int(match.group(1)) 
        for match in speaker_pattern.finditer(original_content)
    ))
    
    print(f"Original speakers found: {all_speakers}")
    
    # Create a mapping of old speaker numbers to new sequential numbers
    speaker_mapping = {
        old: new+1 
        for new, old in enumerate(all_speakers)
    }
    
    print(f"Speaker mapping: {speaker_mapping}")
    
    # Replace only the speaker numbers - crucially using the original string directly
    processed_content = original_content
    for old_num, new_num in speaker_mapping.items():
        if old_num != new_num:  # Only replace if numbers are different
            # Careful pattern to replace just the number
            pattern = f'default\\s+speaker{old_num}\\b'
            replacement = f'default speaker{new_num}'
            processed_content = re.sub(pattern, replacement, processed_content)
    
    # Recalculate SD values if requested
    if recalculate_sd:
        print("Recalculating SD values...")
        sd_count = 0
        
        # Match blocks of TC followed by SD
        tc_sd_pattern = re.compile(r'(TC\s+(\d{2}:\d{2}:\d{2}\.\d{3})\s+-\s+(\d{2}:\d{2}:\d{2}\.\d{3}))\s*\n(SD\s+\(\d+\.\d+\))')
        
        # Function to calculate and replace SD values
        def replace_sd(match):
            nonlocal sd_count
            tc_line = match.group(1)
            start_time = match.group(2)
            end_time = match.group(3)
            sd_line = match.group(4)
            
            # Calculate the new SD value
            new_sd_value = calculate_sd_duration(start_time, end_time)
            new_sd_line = f"SD\t({new_sd_value})"
            
            sd_count += 1
            
            # Replace the SD line while keeping the TC line unchanged
            return f"{tc_line}\n{new_sd_line}"
        
        # Apply the replacement
        processed_content = tc_sd_pattern.sub(replace_sd, processed_content)
        print(f"Recalculated {sd_count} SD values")
    
    # Write processed content exactly as it was
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        f.write(processed_content)
    
    print(f"Processed {input_file} and saved to {output_file}")
    
    # Return result info for testing
    if len(original_content) > 500:
        sample_original = original_content[:500] + "..."
        sample_processed = processed_content[:500] + "..."
    else:
        sample_original = original_content
        sample_processed = processed_content
        
    return {
        "original_content": sample_original,
        "processed_content": sample_processed,
        "speaker_mapping": speaker_mapping
    }

def process_directory(base_dir):
    """
    Process annotation files in train, dev, and test subdirectories following the data_N naming pattern.
    Only processes files specifically named data_1.txt, data_2.txt, etc.
    
    Args:
        base_dir (str): Path to base directory containing train, dev, test subdirectories
    """
    if not os.path.exists(base_dir):
        print(f"Base directory {base_dir} does not exist.")
        return
    
    # List of subdirectories to process
    subdirs = ["train", "dev", "test"]
    total_processed = 0
    
    for subdir in subdirs:
        subdir_path = os.path.join(base_dir, subdir)
        
        if not os.path.exists(subdir_path):
            print(f"Subdirectory {subdir_path} does not exist. Skipping...")
            continue
            
        # Find all .txt files matching the EXACT pattern data_N.txt (where N is a number)
        # This will match data_1.txt, data_2.txt, etc. but not data_12n.txt or other variations
        annotation_files = [f for f in os.listdir(subdir_path) 
                           if f.endswith('.txt') and re.match(r'^data\d+\_\d+\.txt$', f)]
        
        if not annotation_files:
            print(f"No matching annotation files found in {subdir_path}")
            continue
            
        print(f"Found {len(annotation_files)} annotation files to process in {subdir}")
        
        for filename in annotation_files:
            input_path = os.path.join(subdir_path, filename)
            # Use the same filename for output
            process_annotations(input_path)
            print(f"Processed {subdir}/{filename}")
            total_processed += 1
    
    print(f"Completed processing {total_processed} files across train, dev, and test directories")

def split_audio_and_annotations(base_dir, chunk_minutes=20):
    """
    Split audio files and their annotations into chunks.
    
    Args:
        base_dir (str): Base directory containing train/dev/test splits
        chunk_minutes (int, optional): Length of each chunk in minutes. Defaults to 20.
    """
    chunk_ms = chunk_minutes * 60 * 1000

    for split in ["train", "dev", "test"]:
        folder = os.path.join(base_dir, split)
        if not os.path.exists(folder):
            print(f"Split folder {folder} does not exist. Skipping...")
            continue

        all_files = os.listdir(folder)

        # Collect base files (that do NOT already have _1, _2, etc. suffix)
        base_audio_files = [
            f for f in all_files
            if f.endswith(".wav") and not re.match(r".*_\d+\.wav$", f)
        ]

        if not base_audio_files:
            print(f"All files in {folder} already seem chunked. Skipping...")
            continue

        for file in base_audio_files:
            audio_path = os.path.join(folder, file)
            base_name = os.path.splitext(file)[0]
            annotation_path = os.path.join(folder, base_name + ".txt")

            print(f"Processing {audio_path}...")

            # Load audio
            audio = AudioSegment.from_wav(audio_path)
            audio_length_ms = len(audio)

            # Split audio
            chunks = []
            for i in range(0, audio_length_ms, chunk_ms):
                end = min(i + chunk_ms, audio_length_ms)
                chunk = audio[i:end]
                chunk_filename = os.path.join(folder, f"{base_name}_{len(chunks)+1}.wav")
                chunk.export(chunk_filename, format="wav")
                chunks.append((i, end))

            # Split annotation
            if not os.path.exists(annotation_path):
                print(f"Annotation file missing for {base_name}")
                continue

            # Read the annotation file
            with open(annotation_path, 'r', encoding='utf-8', newline='') as f:
                annotation_content = f.read()
            
           
            # Extract the content into blocks
            # A block contains: an optional speaker line, a required TC line, and an optional SD line
            # Find all blocks in the file
            
            # Pattern to match TC lines with their timestamps
            tc_pattern = re.compile(r'TC\s+(\d{2}:\d{2}:\d{2}\.\d{3})\s+-\s+(\d{2}:\d{2}:\d{2}\.\d{3})')
            
            # Split the content into lines
            lines = annotation_content.splitlines()
            
            # Group the content into blocks
            blocks = []
            current_block = []
            speaker_line = None
            
            for line in lines:
                if line.strip().startswith('default'):
                    # Start of a new block with a speaker
                    if current_block:
                        blocks.append((speaker_line, current_block))
                        current_block = []
                    speaker_line = line
                elif line.strip().startswith('TC'):
                    # TC line - core of a block
                    current_block.append(line)
                elif line.strip().startswith('SD') and current_block:
                    # SD line - belongs to the previous TC
                    current_block.append(line)
                    # End of a block
                    blocks.append((speaker_line, current_block))
                    current_block = []
                    speaker_line = None
                elif not line.strip():
                    # Empty line - ignore
                    pass
                else:
                    # Other line - add to current block
                    current_block.append(line)
            
            # Add the last block if there is one
            if current_block:
                blocks.append((speaker_line, current_block))
            
            # Process each chunk
            for idx, (start_ms, end_ms) in enumerate(chunks):
                chunk_blocks = []
                
                # For each block, check if it falls within this chunk
                for speaker_line, block_lines in blocks:
                    # Find the TC line
                    tc_line = None
                    start_time = None
                    end_time = None
                    
                    for line in block_lines:
                        if line.strip().startswith('TC'):
                            tc_line = line
                            match = tc_pattern.search(line)
                            if match:
                                start_time = match.group(1)
                                end_time = match.group(2)
                            break
                    
                    if not tc_line or not start_time or not end_time:
                        continue
                    
                    # Get the timestamp range
                    block_start_ms = timestamp_to_milliseconds(start_time)
                    block_end_ms = timestamp_to_milliseconds(end_time)
                    
                    # Check if this block belongs in this chunk
                    block_in_chunk = (
                        (block_start_ms >= start_ms and block_start_ms < end_ms) or
                        (block_end_ms > start_ms and block_end_ms <= end_ms) or
                        (block_start_ms < start_ms and block_end_ms > end_ms)
                    )
                    
                    if block_in_chunk:
                        # Adjust timestamps for this chunk
                        adj_start_ms = max(0, block_start_ms - start_ms)
                        adj_end_ms = min(end_ms - start_ms, block_end_ms - start_ms)
                        
                        adj_start_time = milliseconds_to_timestamp(adj_start_ms)
                        adj_end_time = milliseconds_to_timestamp(adj_end_ms)
                        
                        # Create adjusted block
                        adjusted_block = []
                        
                        # Add speaker line if it exists
                        if speaker_line:
                            adjusted_block.append(speaker_line)
                        
                        # Process each line in the block
                        for line in block_lines:
                            if line.strip().startswith('TC'):
                                # Replace timestamps in TC line
                                adjusted_line = re.sub(
                                    r'(\d{2}:\d{2}:\d{2}\.\d{3})\s+-\s+(\d{2}:\d{2}:\d{2}\.\d{3})',
                                    f'{adj_start_time} - {adj_end_time}',
                                    line
                                )
                                adjusted_block.append(adjusted_line)
                            elif line.strip().startswith('SD'):
                                # Recalculate SD based on adjusted timestamps
                                new_sd_value = calculate_sd_duration(adj_start_time, adj_end_time)
                                adjusted_block.append(f"SD\t({new_sd_value})")
                            else:
                                # Keep other lines as they are
                                adjusted_block.append(line)
                        
                        # Add the adjusted block to the chunk
                        chunk_blocks.append(adjusted_block)
                
                # Write chunk annotation if there are any blocks
                if chunk_blocks:
                    chunk_path = os.path.join(folder, f"{base_name}_{idx+1}.txt")
                    with open(chunk_path, 'w', encoding='utf-8', newline='') as f:
                        for block in chunk_blocks:
                            f.write('\n'.join(block) + '\n\n')


import os
import sys
import glob
import stat

def list_files_in_subdirectories(base_directory):
    """
    List all files in train, dev, and test subdirectories.
    
    Args:
        base_directory (str): Base directory containing train/dev/test folders
    """
    print(f"\n--- Listing files in subdirectories of {base_directory} ---")
    
    # Subdirectories to check
    subdirs = ['train', 'dev', 'test']
    
    for subdir in subdirs:
        full_subdir_path = os.path.join(base_directory, subdir)
        
        if not os.path.isdir(full_subdir_path):
            print(f"Subdirectory not found: {full_subdir_path}")
            continue
        
        print(f"\nFiles in {full_subdir_path}:")
        try:
            # List all files in the subdirectory
            all_files = os.listdir(full_subdir_path)
            
            # Filter and print only data files
            data_files = [f for f in all_files if f.startswith('data') and (f.endswith('.wav') or f.endswith('.txt'))]
            
            if not data_files:
                print("  No data files found.")
            else:
                for file in data_files:
                    full_path = os.path.join(full_subdir_path, file)
                    try:
                        # Get file details
                        file_stat = os.stat(full_path)
                        print(f"  {file}:")
                        print(f"    Full Path: {full_path}")
                        print(f"    Size: {file_stat.st_size} bytes")
                        print(f"    Permissions: {oct(file_stat.st_mode)}")
                        print(f"    Readable: {os.access(full_path, os.R_OK)}")
                        print(f"    Writable: {os.access(full_path, os.W_OK)}")
                    except Exception as e:
                        print(f"    Error getting details for {file}: {e}")
        except Exception as e:
            print(f"Error listing files in {full_subdir_path}: {e}")

def delete_data_files_in_subdirectories(base_directory, max_files=100, verbose=True):
    """
    Delete .wav and .txt files with names in the pattern data1, data2, etc. 
    from train, dev, and test subdirectories.
    
    Parameters:
    - base_directory: Base directory containing train/dev/test folders
    - max_files: Maximum number of files to check per subdirectory (default is 100)
    - verbose: Whether to print deletion details (default is True)
    
    Returns:
    - Tuple of (deleted_wav_files, deleted_txt_files)
    """
    # Subdirectories to process
    subdirs = ['train', 'dev', 'test']
    
    # List files before deletion for diagnostic purposes
    if verbose:
        list_files_in_subdirectories(base_directory)
    
    deleted_wav_files = []
    deleted_txt_files = []
    
    # Process each subdirectory
    for subdir in subdirs:
        directory = os.path.join(base_directory, subdir)
        
        # Skip if subdirectory doesn't exist
        if not os.path.isdir(directory):
            if verbose:
                print(f"Subdirectory not found: {directory}")
            continue
        
        # Expand pattern to check both exact match and numbered variants
        for i in range(1, max_files + 1):
            patterns = [
                os.path.join(directory, f'data{i}.wav'),
                os.path.join(directory, f'data{i}.txt'),
                os.path.join(directory, f'data{i:02d}.wav'),
                os.path.join(directory, f'data{i:02d}.txt'),
                os.path.join(directory, f'data{i:03d}.wav'),
                os.path.join(directory, f'data{i:03d}.txt')
            ]
            
            for filename in patterns:
                # Use glob to handle potential case variations or minor naming differences
                matching_files = glob.glob(filename)
                
                for match in matching_files:
                    try:
                        # Attempt to change permissions if needed
                        try:
                            # Change permissions to make file writable
                            os.chmod(match, stat.S_IWRITE | stat.S_IREAD)
                        except Exception as perm_err:
                            if verbose:
                                print(f'Permission modification failed for {match}: {perm_err}')
                        
                        # Attempt to delete
                        os.remove(match)
                        
                        if verbose:
                            print(f'Successfully deleted: {match}')
                        
                        # Track deleted files by type
                        if match.endswith('.wav'):
                            deleted_wav_files.append(match)
                        elif match.endswith('.txt'):
                            deleted_txt_files.append(match)
                    
                    except FileNotFoundError:
                        if verbose:
                            print(f'File not found: {match}')
                    except PermissionError:
                        print(f'Permission denied when trying to delete: {match}')
                    except Exception as e:
                        print(f'Error deleting {match}: {e}')
    
    # Summary
    if verbose:
        print(f'\nDeletion Summary:')
        print(f'Total .wav files deleted: {len(deleted_wav_files)}')
        print(f'Total .txt files deleted: {len(deleted_txt_files)}')
    
    # List files after deletion for diagnostic purposes
    if verbose:
        list_files_in_subdirectories(base_directory)
    
    return deleted_wav_files, deleted_txt_files

# Fallback force delete method
def force_delete_files_in_subdirectories(base_directory, max_files=100, verbose=True):
    """
    Attempt to delete files using more aggressive methods.
    """
    # Subdirectories to process
    subdirs = ['train', 'dev', 'test']
    
    deleted_wav_files = []
    deleted_txt_files = []
    
    # Process each subdirectory
    for subdir in subdirs:
        directory = os.path.join(base_directory, subdir)
        
        # Skip if subdirectory doesn't exist
        if not os.path.isdir(directory):
            if verbose:
                print(f"Subdirectory not found: {directory}")
            continue
        
        for i in range(1, max_files + 1):
            patterns = [
                os.path.join(directory, f'data{i}.wav'),
                os.path.join(directory, f'data{i}.txt'),
                os.path.join(directory, f'data{i:02d}.wav'),
                os.path.join(directory, f'data{i:02d}.txt'),
                os.path.join(directory, f'data{i:03d}.wav'),
                os.path.join(directory, f'data{i:03d}.txt')
            ]
            
            for filename in patterns:
                matching_files = glob.glob(filename)
                
                for match in matching_files:
                    try:
                        # Try multiple deletion methods
                        if os.path.exists(match):
                            # Attempt to change permissions
                            try:
                                os.chmod(match, stat.S_IWRITE | stat.S_IREAD | stat.S_IRWXU)
                            except Exception as perm_err:
                                print(f'Permission modification failed for {match}: {perm_err}')
                            
                            # Try different deletion methods
                            try:
                                os.remove(match)
                            except:
                                try:
                                    import shutil
                                    shutil.rmtree(match, ignore_errors=True)
                                except Exception as e:
                                    print(f'Failed to delete {match} using shutil: {e}')
                            
                            if verbose:
                                print(f'Force deleted: {match}')
                            
                            # Track deleted files by type
                            if match.endswith('.wav'):
                                deleted_wav_files.append(match)
                            elif match.endswith('.txt'):
                                deleted_txt_files.append(match)
                    
                    except Exception as e:
                        print(f'Error in force delete of {match}: {e}')
    
    return deleted_wav_files, deleted_txt_files


    
