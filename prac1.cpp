#include <iostream>
#include <vector>
#include <queue>
#include<stack>
#include <omp.h>
#include <chrono>
#include <algorithm>

using namespace std;

class Graph {
    public:
    int V;
    vector<vector<int>> adj;

    Graph(int V) {
        this->V = V;
        adj.resize(V);
    }

    void addEdge(int u, int v) {
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    void sequentialBFS(int start) {
        vector<bool> visited(V, false);
        queue<int> q;
        visited[start] = true;
        q.push(start);

        while (!q.empty()) {
            int node = q.front();
            q.pop();

            for (int neigh : adj[node]) {
                if (!visited[neigh]) {
                    visited[neigh] = true;
                    q.push(neigh);
                }
            }
        }
    }
    void parallelBFS(int start) {
        vector<int> visited(V, 0);
        vector<int> frontier;

        frontier.push_back(start);
        visited[start] = 1;

        while(!frontier.empty()) {
            vector<int> next_frontier;

            if (frontier.size() < 100) {
                for (int node : frontier) {
                    for (int neigh : adj[node]) {
                        if (!visited[neigh]) {
                            visited[neigh] =1;
                            next_frontier.push_back(neigh);
                        }
                    }
                }
            }
            else {
                vector<int> local_buffer;
                local_buffer.reserve(frontier.size() / omp_get_num_threads());

                #pragma omp for schedule(dynamic, 64) nowait
                for(int i=0; i<frontier.size(); i++) {
                    int node = frontier[i];

                    for (int j = adj[node].size() - 1; j >= 0; j--) {
                        int neigh = adj[node][j];
                        int expected = 0;

                        #pragma omp atomic capture
                        {
                            expected = visited[neigh];
                            visited[neigh] = 1;
                        }

                        if (expected == 0) {
                            local_buffer.push_back(neigh);
                        }
                    }
                }
                #pragma omp critical
                {
                    next_frontier.insert(next_frontier.end(), local_buffer.begin(), local_buffer.end());
                }
            }
            reverse(next_frontier.begin(), next_frontier.end());
            frontier.swap(next_frontier);
        }
    }
};
