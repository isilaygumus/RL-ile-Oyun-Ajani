using System.Collections;
using System.Collections.Generic;
using System.ComponentModel;
using UnityEngine;

public class GroundScroller : MonoBehaviour
{
    [SerializeField] private float scrollSpeed = 0.34f;

    private Material material;
    private Vector2 offset;

    void Awake()
    {
        material = GetComponent<SpriteRenderer>().material;
    }

    void Update()
    {
        if (GameManager.Instance.GameState == GameState.GameOver) return;

        offset.x += scrollSpeed * Time.deltaTime;

        material.mainTextureOffset = offset; 
    }
}
