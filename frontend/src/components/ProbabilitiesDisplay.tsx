import React from 'react';

interface ProbabilitiesDisplayProps {
    probabilities: number[] | null;
}

class ProbabilitiesDisplay extends React.Component<ProbabilitiesDisplayProps> {
    render() {
        const { probabilities } = this.props;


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
                        </div>
                      ))}
                    </div>
                  </div>
        )
    }
}
export default ProbabilitiesDisplay;