import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import PredictScreen from './PredictScreen';
import SubmissionsScreen from './SubmissionsScreen';
import './App.css';

const App: React.FC = () => {
  return (
    <div className="App">
      <header className="App-header">
        <h1>MNIST Digit Recognition</h1>
        <p>Draw a digit in the canvas below and click submit to get a prediction!</p>
      </header>
      <Router>
        <Routes>
          <Route path="/" element={<PredictScreen />} />
          <Route path="/submissions" element={<SubmissionsScreen />} />
        </Routes>
      </Router>
    </div>
  );
};

export default App;
