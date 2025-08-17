import os
import re
from datetime import datetime, timedelta
from pydub import AudioSegment

def timestamp_to_milliseconds(timestamp):
    """Convert timestamp string to milliseconds."""
    try:
        # Try parsing with datetime first
        t = datetime.strptime(timestamp, "%H:%M:%S.%f")
        delta = timedelta(hours=t.hour, minutes=t.minute, seconds=t.second, microseconds=t.microsecond)
        return int(delta.total_seconds() * 1000)
    except ValueError:
        # If datetime parsing fails, try manual parsing
        parts = timestamp.split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        
        total_milliseconds = (hours * 3600 + minutes * 60 + seconds) * 1000
        return int(total_milliseconds)

def milliseconds_to_timestamp(ms):
    """Convert milliseconds to timestamp string."""
    total_seconds = ms / 1000
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"

def process_audio_and_annotations(base_dir, chunk_minutes=20):
    """
    1. Split audio files and annotations into chunks
    2. Adjust timestamps in the annotation files to be relative to each chunk
    
    Parameters:
    base_dir (str): Base directory containing train/dev/test folders
    chunk_minutes (int): Length of each chunk in minutes
    """
    chunk_ms = chunk_minutes * 60 * 1000
    total_files_processed = 0
    total_files_adjusted = 0
    
    # Process each split directory
    for split in ["train", "dev", "test"]:
        folder = os.path.join(base_dir, split)
        if not os.path.exists(folder):
            continue
            
        print(f"Processing {split} directory...")
        
        # Get all files in the directory
        all_files = os.listdir(folder)
        
        # First pass: Check for existing chunked files
        if any(re.match(r".*_\d+\.txt$", f) and not re.match(r".*_\d+n\.txt$", f) for f in all_files):
            print(f"Found existing chunked files in {folder}. Will adjust timestamps for these files...")
            
            # Find chunked annotation files that don't already have adjusted versions
            chunked_annotation_files = [
                f for f in all_files
                if f.endswith(".txt") and 
                re.match(r".*_\d+\.txt$", f) and 
                not re.match(r".*_\d+n\.txt$", f) and
                not os.path.exists(os.path.join(folder, f[:-4] + 'n.txt'))  # Check if *n.txt version exists
            ]
            
            # Process each chunked file to adjust timestamps
            for file in chunked_annotation_files:
                file_path = os.path.join(folder, file)
                
                # Determine which chunk number this is
                chunk_match = re.search(r"_(\d+)\.txt$", file)
                if not chunk_match:
                    continue
                    
                chunk_num = int(chunk_match.group(1))
                base_name = file[:-len(f"_{chunk_num}.txt")]
                
                # Calculate the start time for this chunk
                start_ms = (chunk_num - 1) * chunk_ms
                
                # Read the original chunked annotation file
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                except Exception as e:
                    print(f"  Error reading file {file_path}: {e}")
                    continue
                
                # Group lines into blocks (default speaker line, TC line, SD line)
                blocks = []
                block = []
                for line in lines:
                    if line.strip() == "":
                        continue
                    block.append(line)
                    if line.startswith("SD"):
                        blocks.append(block)
                        block = []
                
                # If there's a partial block at the end, add it too
                if block:
                    blocks.append(block)
                
                # Process each block and adjust timestamps
                adjusted_blocks = []
                for block in blocks:
                    adjusted_block = []
                    for line in block:
                        if line.startswith("TC"):
                            # Extract timestamps
                            timestamps = re.findall(r"\d{2}:\d{2}:\d{2}\.\d{3}", line)
                            if len(timestamps) == 2:
                                start_time = timestamps[0]
                                end_time = timestamps[1]
                                
                                # Convert to milliseconds
                                start_time_ms = timestamp_to_milliseconds(start_time)
                                end_time_ms = timestamp_to_milliseconds(end_time)
                                
                                # Adjust relative to chunk start
                                adjusted_start_ms = start_time_ms - start_ms
                                adjusted_end_ms = end_time_ms - start_ms
                                
                                # Make sure we don't get negative times
                                adjusted_start_ms = max(0, adjusted_start_ms)
                                adjusted_end_ms = max(0, adjusted_end_ms)
                                
                                # Convert back to timestamp format
                                adjusted_start = milliseconds_to_timestamp(adjusted_start_ms)
                                adjusted_end = milliseconds_to_timestamp(adjusted_end_ms)
                                
                                # Create adjusted line
                                adjusted_line = f"TC\t{adjusted_start} - {adjusted_end}\n"
                                adjusted_block.append(adjusted_line)
                            else:
                                adjusted_block.append(line)
                        else:
                            adjusted_block.append(line)
                    
                    adjusted_blocks.append(adjusted_block)
                
                # Write adjusted chunk file
                adjusted_chunk_path = os.path.join(folder, f"{base_name}_{chunk_num}n.txt")
                with open(adjusted_chunk_path, 'w', encoding='utf-8') as f:
                    for block in adjusted_blocks:
                        f.writelines(block)
                
                print(f"  Created adjusted annotation file: {adjusted_chunk_path}")
                total_files_adjusted += 1
            
        # Second pass: Process base audio files (not already chunked)
        base_audio_files = [
            f for f in all_files
            if f.endswith(".wav") and not re.match(r".*_\d+n\.wav$", f)
        ]
        
        if not base_audio_files:
            print(f"No base audio files to process in {folder}.")
            continue
            
        # Process each base audio file
        for file in base_audio_files:
            audio_path = os.path.join(folder, file)
            base_name = os.path.splitext(file)[0]
            annotation_path = os.path.join(folder, base_name + ".txt")
            
            print(f"Processing {audio_path}...")
            
            # Load audio
            try:
                audio = AudioSegment.from_wav(audio_path)
                audio_length_ms = len(audio)
            except Exception as e:
                print(f"Error loading audio {audio_path}: {e}")
                continue
                
            # Split audio into chunks
            chunks = []
            for i in range(0, audio_length_ms, chunk_ms):
                end = min(i + chunk_ms, audio_length_ms)
                chunk = audio[i:end]
                chunk_num = len(chunks) + 1
                chunk_filename = os.path.join(folder, f"{base_name}_{chunk_num}n.wav")
                
                # Skip if the chunk file already exists
                if os.path.exists(chunk_filename):
                    print(f"  Chunk file already exists: {chunk_filename}. Skipping...")
                    chunks.append((i, end, chunk_num))
                    continue
                    
                chunk.export(chunk_filename, format="wav")
                chunks.append((i, end, chunk_num))
                print(f"  Created chunk {chunk_num}: {chunk_filename}")
                total_files_processed += 1
                
            # Check if annotation file exists
            if not os.path.exists(annotation_path):
                print(f"Annotation file missing for {base_name}")
                continue
                
            # Read annotation file
            with open(annotation_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            # Group lines into blocks (each block starts with a default line and ends with SD)
            blocks = []
            block = []
            for line in lines:
                if line.strip() == "":
                    continue
                block.append(line)
                if line.startswith("SD"):
                    blocks.append(block)
                    block = []
            
            # If there's a partial block at the end, add it too
            if block:
                blocks.append(block)
                
            # Create annotation chunks
            for start_ms, end_ms, chunk_num in chunks:
                chunk_blocks = []
                
                # Find blocks that belong to this chunk
                for block in blocks:
                    for line in block:
                        if line.startswith("TC"):
                            timestamp_match = re.search(r"\d{2}:\d{2}:\d{2}\.\d{3}", line)
                            if timestamp_match:
                                timestamp = timestamp_match.group(0)
                                time_ms = timestamp_to_milliseconds(timestamp)
                                
                                if start_ms <= time_ms < end_ms:
                                    # This block belongs to this chunk
                                    chunk_blocks.append(block)
                                    break
                
                # Check if original chunk file already exists
                chunk_annotation_path = os.path.join(folder, f"{base_name}_{chunk_num}.txt")
                if not os.path.exists(chunk_annotation_path):
                    # Write original chunk file (with original timestamps)
                    with open(chunk_annotation_path, 'w', encoding='utf-8') as f:
                        for block in chunk_blocks:
                            f.writelines(block)
                    print(f"  Created original annotation chunk: {chunk_annotation_path}")
                
                # Check if adjusted chunk file already exists
                adjusted_chunk_path = os.path.join(folder, f"{base_name}_{chunk_num}n.txt")
                if os.path.exists(adjusted_chunk_path):
                    print(f"  Adjusted file already exists: {adjusted_chunk_path}. Skipping...")
                    continue
                
                # Create adjusted chunk file (with relative timestamps)
                adjusted_blocks = []
                for block in chunk_blocks:
                    adjusted_block = []
                    for line in block:
                        if line.startswith("TC"):
                            # Extract timestamps
                            timestamps = re.findall(r"\d{2}:\d{2}:\d{2}\.\d{3}", line)
                            if len(timestamps) == 2:
                                start_time = timestamps[0]
                                end_time = timestamps[1]
                                
                                # Convert to milliseconds
                                start_time_ms = timestamp_to_milliseconds(start_time)
                                end_time_ms = timestamp_to_milliseconds(end_time)
                                
                                # Adjust relative to chunk start
                                adjusted_start_ms = start_time_ms - start_ms
                                adjusted_end_ms = end_time_ms - start_ms
                                
                                # Make sure we don't get negative times
                                adjusted_start_ms = max(0, adjusted_start_ms)
                                adjusted_end_ms = max(0, adjusted_end_ms)
                                
                                # Convert back to timestamp format
                                adjusted_start = milliseconds_to_timestamp(adjusted_start_ms)
                                adjusted_end = milliseconds_to_timestamp(adjusted_end_ms)
                                
                                # Create adjusted line
                                adjusted_line = f"TC\t{adjusted_start} - {adjusted_end}\n"
                                adjusted_block.append(adjusted_line)
                            else:
                                adjusted_block.append(line)
                        else:
                            adjusted_block.append(line)
                    
                    adjusted_blocks.append(adjusted_block)
                
                # Write adjusted chunk file
                with open(adjusted_chunk_path, 'w', encoding='utf-8') as f:
                    for block in adjusted_blocks:
                        f.writelines(block)
                
                print(f"  Created adjusted annotation chunk: {adjusted_chunk_path}")
                total_files_adjusted += 1
    
    print(f"Processing complete! Created {total_files_processed} chunk files and adjusted {total_files_adjusted} annotation files.")
    return total_files_processed, total_files_adjusted
