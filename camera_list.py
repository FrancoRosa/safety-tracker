from pathlib import Path

def list_cameras_linux():
    cams = []
    for p in sorted(Path("/sys/class/video4linux").glob("video*")):
        idx = int(p.name.replace("video", ""))
        name_file = p / "name"
        name = name_file.read_text().strip() if name_file.exists() else p.name
        cams.append((idx, name))
    return cams
