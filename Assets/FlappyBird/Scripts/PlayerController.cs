using UnityEngine.InputSystem;
using UnityEngine;

public class PlayerController : MonoBehaviour
{
    [Header("Floating")]
    [SerializeField] private float floatAmplitude = 0.1f;
    [SerializeField] private float floatSpeed = 4f;

    [Header("Movement")]
    // Eski fizik: Physics2D gravity (-9.81) * Gravity Scale (2.5) = -24.525
    [SerializeField] private float yercekimi = -24.525f;
    // Eski fizik: velocity.y = 0 + jumpForce (Inspector'da 5) / mass (1) = 5
    [SerializeField] private float ziplamaHizi = 5f;
    [SerializeField] private float rotationSpeed = 20f;

    private Rigidbody2D rg;
    private Vector3 startPosition;
    private float verticalVelocity;

    public float VerticalVelocity => verticalVelocity;

    public float Yercekimi
    {
        get => yercekimi;
        set => yercekimi = value;
    }

    private void Awake()
    {
            rg = GetComponent<Rigidbody2D>();
            rg.bodyType = RigidbodyType2D.Kinematic;
            // Kinematic gövde statik (borular) ve kinematic (zemin) collider'larla
            // ancak bu açıkken temas üretir; OnCollisionEnter2D buna bağlı.
            rg.useFullKinematicContacts = true;
    }

    private void FixedUpdate()
    {
        if (!rg.simulated) return;
        if (GameManager.Instance.GameState != GameState.Playing) return;

        float dt = Time.fixedDeltaTime;
        verticalVelocity += yercekimi * dt;
        rg.MovePosition(rg.position + Vector2.up * verticalVelocity * dt);
    }
    void Start()
    {
        startPosition = Vector3.zero;
        rg.simulated = false;
    }
    void Update()
    {
        if (GameManager.Instance.GameState == GameState.Home || GameManager.Instance.GameState == GameState.GetReady)
        {
            FloatIdle();
        }
        else
        {
            RotateBird();
        }
    }
    private void FloatIdle()
    {
        float newY = startPosition.y + Mathf.Sin(Time.time * floatSpeed) * floatAmplitude;
        transform.position = new Vector3(startPosition.x, newY, startPosition.z);
    }
    private void RotateBird()
    {
        float angle = Mathf.Clamp(verticalVelocity * 5f, -90f, 30f);

        transform.rotation = Quaternion.Lerp(
            transform.rotation,
            Quaternion.Euler(0,0,angle),
            rotationSpeed * Time.deltaTime
        );
    }
    public void OnTap(InputAction.CallbackContext context)
    {
        if(!context.performed) return;
        if(GameManager.Instance.GameState == GameState.Home) return;
        if (GameManager.Instance.GameState == GameState.GameOver)
        {
            GameManager.Instance.PrepareGetReady();
            GetComponent<SpriteRenderer>().enabled = true;
            rg.simulated = false;
            return;
        }

        if(GameManager.Instance.GameState == GameState.GetReady)
        {
            GameManager.Instance.GamePlay();
            rg.simulated = true;   
            return;     
        }
        
        Jump();
    }

    public void Jump()
    {
        verticalVelocity = ziplamaHizi;
    }

    private void OnCollisionEnter2D(Collision2D collision){
        if(GameManager.Instance.GameState == GameState.GameOver) return;
        if (!collision.collider.CompareTag("Obstacle")) return;

        GameManager.Instance.GameOver();

    }

    public void ResetPlayer()
    {
        rg.simulated = false;
        verticalVelocity = 0f;
        rg.velocity = Vector2.zero;
        rg.angularVelocity = 0f;
        startPosition = new Vector3(0f, -0.86f, 0f);
        transform.position = startPosition;
        transform.rotation = Quaternion.identity;


    }
}
