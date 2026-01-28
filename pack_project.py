import os
import zipfile

def zip_project(output_filename="project_code.zip"):
    # Folders to exclude
    EXCLUDE_DIRS = {'venv', 'chroma_db', '__pycache__', '.git', '.vscode', '.idea'}
    EXCLUDE_FILES = {output_filename, '.env', 'chroma.sqlite3'} # Skip the zip itself and secrets

    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk('.'):
            # Modify dirs in-place to skip excluded directories
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            
            for file in files:
                if file in EXCLUDE_FILES:
                    continue
                if file.endswith('.pyc') or file.endswith('.pyo') or file.endswith('.pyd'):
                    continue
                    
                file_path = os.path.join(root, file)
                # Archive name should be relative to project root
                arcname = os.path.relpath(file_path, '.')
                print(f"Adding {arcname}")
                zipf.write(file_path, arcname)

    print(f"\nSuccessfully created {output_filename}")
    print(f"File size: {os.path.getsize(output_filename) / 1024:.2f} KB")

if __name__ == "__main__":
    zip_project()