const leaderboardList = document.getElementById('leaderboard-list');

async function initLeaderboard() {
    const response = await fetch('http://127.0.0.1:8000/leaderboard');
    const data = await response.json();
    console.log(data);

    for (const user of Object.entries(data)) {
        console.log(user[0], user[1]);
        child = document.createElement('li');
        child.textContent = `${user[0]}: ${user[1]}`;
        leaderboardList.appendChild(child);
    };
};

initLeaderboard();