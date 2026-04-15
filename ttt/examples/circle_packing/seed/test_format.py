import numpy as np
import sys

try:
    import initial_program
except ImportError:
    print("FAILED: Cannot import initial_program.py")
    sys.exit(1)

def test():
    try:
        centers, radii, sum_radii = initial_program.run()
    except Exception as e:
        print(f"FAILED: run() raised exception: {e}")
        sys.exit(1)
        
    print(f"centers shape: {centers.shape}")
    print(f"radii shape: {radii.shape}")
    print(f"sum_radii: {sum_radii}")
    
    assert centers.shape == (26, 2), f"Expected centers shape (26, 2), got {centers.shape}"
    assert radii.shape == (26,), f"Expected radii shape (26,), got {radii.shape}"
    assert not np.isnan(centers).any(), "NaN in centers"
    assert not np.isnan(radii).any(), "NaN in radii"
    
    print("SUCCESS: Format and basic shapes are correct.")

if __name__ == "__main__":
    test()
