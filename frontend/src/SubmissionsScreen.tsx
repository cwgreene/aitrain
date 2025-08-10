import React from 'react';
import './App.css';

const SubmissionsScreen: React.FC = () => {
  return (
    <main className="App-main">
      <div className="submissions-container">
        <h2>Submissions</h2>
        <p>View your previous digit recognition submissions here.</p>
      </div>
    </main>
  );
};

export default SubmissionsScreen;