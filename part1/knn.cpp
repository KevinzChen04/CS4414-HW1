#include "knn.hpp"
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath> // For std::abs
#include <queue> // For std::priority_queue

// Definition of static member
Embedding_T Node::queryEmbedding;


float distance(const Embedding_T &a, const Embedding_T &b)
{
    return std::abs(a - b);
}


constexpr float getCoordinate(Embedding_T e, size_t axis)
{
    return e;  // scalar case
}



Node* buildKD(std::vector<std::pair<Embedding_T,int>>& items, int startIndex, int endIndex) {
    if (startIndex == endIndex) {
        return nullptr;
    }
    int median = (startIndex + endIndex) / 2;
    std::pair<Embedding_T, int>* medianItem = &items.at(median);
    
    Node* rootNode = new Node();
    rootNode->embedding = medianItem->first;
    rootNode->idx = medianItem->second;

    rootNode->left = buildKD(items, startIndex, median);
    rootNode->right = buildKD(items, median + 1, endIndex);
    
    return rootNode;
}

// Build a balanced KD‐tree by splitting on median at each level.
Node* buildKD(std::vector<std::pair<Embedding_T,int>>& items, int depth) {
    // Sort items by embedding values to ensure proper BST property
    std::sort(items.begin(), items.end(), 
        [](const std::pair<Embedding_T, int>& a, const std::pair<Embedding_T, int>& b) {
            return a.first < b.first;
        });
    
    return buildKD(items, 0, items.size());
}


void checkTreeHelper(Node* root, int depth, int& size) {
    if (!root) return;
    
    size++; // Count this node
    
    // Get the splitting dimension for this level
    int axis = depth % 1; // Since we're dealing with scalar embeddings, axis is always 0
    
    // Check left subtree: all values should be <= current node's value
    if (root->left) {
        if (getCoordinate(root->left->embedding, axis) > getCoordinate(root->embedding, axis)) {
            std::cerr << "Error: Left child value " << getCoordinate(root->left->embedding, axis) 
                      << " is greater than parent value " << getCoordinate(root->embedding, axis) 
                      << " at depth " << depth << std::endl;
            exit(1);
        }
        checkTreeHelper(root->left, depth + 1, size);
    }
    
    // Check right subtree: all values should be > current node's value
    if (root->right) {
        if (getCoordinate(root->right->embedding, axis) <= getCoordinate(root->embedding, axis)) {
            std::cerr << "Error: Right child value " << getCoordinate(root->right->embedding, axis) 
                      << " is not greater than parent value " << getCoordinate(root->embedding, axis) 
                      << " at depth " << depth << std::endl;
            exit(1);
        }
        checkTreeHelper(root->right, depth + 1, size);
    }
}

// verify that the tree is correct
void checkTree(Node* root, int size) {
    if (!root) {
        if (size != 0) {
            std::cerr << "Error: Tree is empty but expected size " << size << std::endl;
            exit(1);
        }
        return;
    }
    
    // Check the tree recursively starting from depth 0
    int actualSize = 0;
    checkTreeHelper(root, 0, actualSize);
    
    // Verify the tree size matches the expected size
    if (size >= 0 && actualSize != size) {
        std::cerr << "Error: Tree size mismatch. Expected: " << size << ", Actual: " << actualSize << std::endl;
        exit(1);
    }
}

void freeTree(Node *node) {
    if (!node) return;
    freeTree(node->left);
    freeTree(node->right);
    delete node;
}


void addToMaxHeap(MaxHeap &heap, PQItem item, int k) {
    heap.push(item);
    if (heap.size() > (size_t) k) {
        heap.pop();
    }
}

void knnSearch(Node *node,
               int depth,
               int K,
               MaxHeap &heap)
{
    if (node == nullptr) return;

    float queryNodeDistance = std::abs(node->embedding - Node::queryEmbedding);
    PQItem item = std::make_pair(queryNodeDistance, node->idx);
    
    if (heap.size() < (size_t) K) {
        heap.push(item);
    } else if (queryNodeDistance < heap.top().first) {
        heap.pop();
        heap.push(item);
    }

    Node* nearSubtree = nullptr;
    Node* farSubtree = nullptr;
    
    if (Node::queryEmbedding < node->embedding) {
        nearSubtree = node->left;
        farSubtree = node->right;
    } else {
        nearSubtree = node->right;
        farSubtree = node->left;
    }

    if (nearSubtree != nullptr) {
        knnSearch(nearSubtree, depth + 1, K, heap);
    }
    if (farSubtree != nullptr) {
        if (heap.size() < (size_t) K) {
            knnSearch(farSubtree, depth + 1, K, heap);
        } else if (queryNodeDistance <  heap.top().first) {
            knnSearch(farSubtree, depth + 1, K, heap);
        }
    }
}

void knnCorrectnessCheck(std::vector<std::pair<Embedding_T, int>> allPoints, Node *root, int k, std::vector<PQItem> out) {
    // Create a min-heap to find the k nearest neighbors by brute force
    MinHeap minHeap;
    
    Embedding_T query = Node::queryEmbedding;
    
    for (const auto& point : allPoints) {
        float dist = distance(query, point.first);
        minHeap.push({dist, point.second});
    }
    
    std::vector<PQItem> expectedResults;
    for (int i = 0; i < k && !minHeap.empty(); i++) {
        expectedResults.push_back(minHeap.top());
        minHeap.pop();
    }
    
    std::sort(expectedResults.begin(), expectedResults.end());
    
    // Compare the results
    if (expectedResults.size() != out.size()) {
        std::cerr << "Error: KNN result size mismatch. Expected: " << expectedResults.size() 
                  << ", Got: " << out.size() << std::endl;
        exit(1);
    }
    
    for (size_t i = 0; i < expectedResults.size(); i++) {
        if (expectedResults[i].second != out[i].second) {
            std::cerr << "Error: KNN result mismatch at position " << i 
                      << ". Expected index: " << expectedResults[i].second 
                      << ", Got index: " << out[i].second << std::endl;
            exit(1);
        }
    }
}