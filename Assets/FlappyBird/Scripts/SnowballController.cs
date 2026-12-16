using UnityEngine;

[RequireComponent(typeof(CircleCollider2D))]
public class SnowballController : MonoBehaviour
{
    [SerializeField] private float hideXPosition = -10f;

    [Header("Sprite animation (optional)")]
    [SerializeField] private Sprite[] frames;         
    [SerializeField] private float framesPerSecond = 10f;

    private PipeSpawner spawner;
    private SpriteRenderer spriteRenderer;
    private CircleCollider2D circle;
    private float moveSpeed = 2f;
    private float animTime;

    public float MoveSpeed
    {
        get => moveSpeed;
        set => moveSpeed = value;
    }

    public float Radius => circle.radius * Mathf.Max(transform.lossyScale.x, transform.lossyScale.y);

    private void Awake()
    {
        spriteRenderer = GetComponent<SpriteRenderer>();
        circle = GetComponent<CircleCollider2D>();
    }

    public void Initialize(PipeSpawner pipeSpawner)
    {
        spawner = pipeSpawner;
    }

    private void OnEnable()
    {
        animTime = 0f;
    }

    private void FixedUpdate()
    {
        if (GameManager.Instance.GameState != GameState.Playing) return;

        transform.position += Vector3.left * moveSpeed * Time.fixedDeltaTime;

        if (transform.position.x < hideXPosition)
        {
            spawner.ReturnSnowballToPool(this);
        }
    }

    private void Update()
    {
        if (frames == null || frames.Length == 0 || spriteRenderer == null) return;
        animTime += Time.deltaTime;
        int i = (int)(animTime * framesPerSecond) % frames.Length;
        spriteRenderer.sprite = frames[i];
    }
}
