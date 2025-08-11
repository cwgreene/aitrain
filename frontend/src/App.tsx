import React, { useState } from 'react';
import PredictScreen from './screens/PredictScreen';
import SubmissionsScreen from './screens/SubmissionsScreen';
import './App.css';

type TabType = 'predict' | 'submissions';

const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabType>('predict');

  return (
    <div className="App">
      <header className="App-header">
        <h1>MNIST Digit Recognition</h1>
        <p>Draw a digit in the canvas below and click submit to get a prediction!</p>
      </header>
      
      <nav className="tab-bar">
        <button
          className={`tab-button ${activeTab === 'predict' ? 'active' : ''}`}
          onClick={() => setActiveTab('predict')}
        >
          Predict
        </button>
        <button
          className={`tab-button ${activeTab === 'submissions' ? 'active' : ''}`}
          onClick={() => setActiveTab('submissions')}
        >
          Submissions
        </button>
      </nav>

      {activeTab === 'predict' && <PredictScreen />}
      {activeTab === 'submissions' && <SubmissionsScreen />}
    </div>
  );
};

export default App;
