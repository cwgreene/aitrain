import React from 'react';
import './ProbabilitiesDisplay.css';

interface ProbabilitiesDisplayProps {
    probabilities: number[] | null;
    originalImage?: string;
}

interface ProbabilitiesDisplayState {
    selectedDigit: number | null;
    corrections: { [key: number]: boolean };
}

class ProbabilitiesDisplay extends React.Component<ProbabilitiesDisplayProps, ProbabilitiesDisplayState> {
    constructor(props: ProbabilitiesDisplayProps) {
        super(props);
        this.state = {
            selectedDigit: null,
            corrections: {}
        };
    }

    handleCheckboxChange = (digit: number, checked: boolean) => {
        this.setState({
            corrections: {
                ...this.state.corrections,
                [digit]: checked
            },
            selectedDigit: checked ? digit : (this.state.selectedDigit === digit ? null : this.state.selectedDigit)
        });
    };

    handleSubmitCorrection = async () => {
        const correctedDigit = Object.keys(this.state.corrections).find(key => 
            this.state.corrections[parseInt(key)]
        );
        
        if (!correctedDigit || !this.props.originalImage) {
            console.error('No correction selected or original image missing');
            return;
        }

        try {
            const response = await fetch('/api/submit-labeled', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    image: this.props.originalImage,
                    label: parseInt(correctedDigit)
                }),
            });

            if (response.ok) {
                console.log('Correction submitted successfully');
                this.setState({ corrections: {}, selectedDigit: null });
            } else {
                console.error('Failed to submit correction');
            }
        } catch (error) {
            console.error('Error submitting correction:', error);
        }
    };

    render() {
        const { probabilities } = this.props;
        const hasCorrections = Object.values(this.state.corrections).some(checked => checked);


        if (!probabilities || probabilities.length === 0) {
            return <div></div>;
        }

        return (<div>
                    <h3>All Digit Probabilities:</h3>
                    <div className="probability-bars">
                      {probabilities.map((prob, index) => (
                        <div key={index} className="probability-item">
                          <span className="digit-label">{index}:</span>
                          <div className="probability-bar">
                            <div 
                              className="probability-fill"
                              style={{ width: `${(prob * 100)}%` }}
                            ></div>
                          </div>
                          <span className="probability-value">{(prob * 100).toFixed(1)}%</span>
                          <label className="correction-checkbox">
                            <input
                              type="checkbox"
                              checked={this.state.corrections[index] || false}
                              onChange={(e) => this.handleCheckboxChange(index, e.target.checked)}
                            />
                            <span className="checkmark"></span>
                          </label>
                        </div>
                      ))}
                    </div>
                    {hasCorrections && (
                      <button 
                        className="submit-correction-btn"
                        onClick={this.handleSubmitCorrection}
                      >
                        Submit Correction
                      </button>
                    )}
                  </div>
        )
    }
}
export default ProbabilitiesDisplay;