import React from 'react';
import sampleData from '../../sample_data.json';
import './SampleButtons.css';

interface SampleButtonsProps {
  onSampleSelect: (imageData: string) => void;
}

const SampleButtons: React.FC<SampleButtonsProps> = ({ onSampleSelect }) => {
  const invertImage = (imageDataUrl: string): Promise<string> => {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        
        if (!ctx) {
          resolve(imageDataUrl);
          return;
        }

        canvas.width = img.width;
        canvas.height = img.height;

        // Draw the image
        ctx.drawImage(img, 0, 0);

        // Get image data
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const data = imageData.data;

        // Invert colors (RGB only, keep alpha)
        for (let i = 0; i < data.length; i += 4) {
          data[i] = 255 - data[i];     // Red
          data[i + 1] = 255 - data[i + 1]; // Green
          data[i + 2] = 255 - data[i + 2]; // Blue
          // data[i + 3] is alpha, leave unchanged
        }

        // Put the inverted image data back
        ctx.putImageData(imageData, 0, 0);

        // Convert to data URL
        resolve(canvas.toDataURL('image/png'));
      };
      img.src = imageDataUrl;
    });
  };

  const handleSampleClick = async (sample: any) => {
    try {
      const invertedImage = await invertImage(sample.image_data);
      onSampleSelect(invertedImage);
    } catch (error) {
      console.error('Error inverting image:', error);
      // Fallback to original image if inversion fails
      onSampleSelect(sample.image_data);
    }
  };

  return (
    <div className="sample-buttons">
      <h3>Try Sample Digits:</h3>
      <div className="sample-grid">
        {sampleData.map((sample) => (
          <button
            key={sample.digit}
            className="sample-button"
            onClick={() => handleSampleClick(sample)}
            title={`Sample digit ${sample.digit}`}
          >
            <img 
              src={sample.image_data} 
              alt={`Digit ${sample.digit}`}
              className="sample-image"
            />
            <span className="sample-label">{sample.digit}</span>
          </button>
        ))}
      </div>
    </div>
  );
};

export default SampleButtons;