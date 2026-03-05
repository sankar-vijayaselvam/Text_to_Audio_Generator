import sys
import torch
import soundfile as sf
from pathlib import Path

def main():
    
    
    print("MagpieTTS — Local GPU Inference Test")

    from nemo.collections.tts.models import MagpieTTSModel
        
    model = MagpieTTSModel.from_pretrained("nvidia/magpie_tts_multilingual_357m")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = model.to(device)
    
    model.eval()
    
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    
    SPEAKER_MAP = {
    'John' : 0,   # Public domain voice (LibriVox) ( He speak better...)(Does not repeate same words)
    'Sofia': 1,   # Proprietary  ( she will be seem as a better voice and pronounce words in my given input wit a clear languge)(If the text will end with question mark she will read 2 times...)
    'Aria' : 2,   # Proprietary  ( better natural pauses betwen the speech...)(but missed some words instead of read the already read words but very rare case)
    'Jason': 3,   # Proprietary  ( He missed some words in the given input)
    'Leo'  : 4,   # Proprietary  ( He got struggled while generate a voice like quotes are located. a long break between sentence and skipped some words)
}
    
    TRANSCRIPTION = "What is Gravity? A brief history. The latest explanation of gravity as the curvature of spacetime is from Einstein’s theory of general relativity. However, it was Newton who put forth the first proper explanation of gravity as a force. Gravity is a force! Around 16th century is when astronomers such as Galileo, Brahe & Kepler discover that planets revolve around the Sun in an elliptical path (Kepler’s Laws). But why? Thats when Issac Newton comes up with his Laws of Motion and the concept of inertia & force. He further observes that there must be an imaginary force that makes things fall to the ground or the Moon circle the Earth. Newton calls this force “gravity”. Through his Law of Universal Gravitation, he states that two objects with mass attract each other with this mysterious force (proportional to their masses, inversely proportional to the distance between them). “Gravity is a force.” Newton’s work helps explain a lot of things. The most interesting one is the discovery of a new planet – Neptune. It’s known that Uranus has a deviated orbit, but the reason is unknown. According to Newton’s gravity, it must be another planet. Coordinates are back calculated using gravity equations, telescopes are pointed to the exact coordinates, and voilà – Neptune! However, Newton’s work doesn’t answer all questions. For example, why does Mercury’s orbit wobble? Maybe another planet? but none is discovered."
    LANGUAGE = "en"
    PERSON = "John" 
    
    with torch.no_grad():
        audio, _ = model.do_tts(
            TRANSCRIPTION,
            language=LANGUAGE,
            apply_TN=True,
            speaker_index=SPEAKER_MAP[PERSON],
        )
        
    audio_np = audio.squeeze().cpu().float().numpy()
    out_path = output_dir / f"{PERSON}_{LANGUAGE}.wav"
    sf.write(str(out_path), audio_np, samplerate=22050)
    duration = len(audio_np) / 22050
    print(f"Saved {duration:.2f}s → {out_path} ")
    
    
if __name__ == "__main__":
    main()  
        
